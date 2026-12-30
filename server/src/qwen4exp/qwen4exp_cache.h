// Qwen4ExpCache — KV + gated-delta-net state for Qwen3.8-Flash-Next.
// Hybrid cache: 12 full-attention layers own K/V, 36 linear-attention layers
// own a fixed recurrent state plus a depthwise-conv history. Shapes match the
// GGUF tensor layout.

#pragma once

#include "qwen4exp_internal.h"
#include "qwen4exp_mrope.h"
#include "qwen4exp_mtp.h"

#include "common/batching/moe_batch_policy.h"
#include "common/kvflash_pager.h"
#include "common/owned_snapshot.h"
#include "common/pinned_transfer.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <limits>
#include <memory>
#include <vector>
#include <utility>

namespace luce::common {

// UMA graph-input ring: forward inputs in pinned host memory the iGPU reads
// over GTT (no H2D staging). Two slots rotate so the host never overwrites
// inputs a still-submitted graph may read.
struct Qwen4ExpInputRing {
    bool                  enabled    = false;
    int                   next_slot  = 0;
    uint64_t              writes     = 0;      // slots handed out since enable
    ggml_backend_buffer_t buf        = nullptr;
    char *                base       = nullptr;
    size_t                slot_bytes = 0;
    // Per-slot section layout: [ embd | positions | ple | mask ].
    size_t                embd_off = 0, pos_off = 0, ple_off = 0, mask_off = 0;
    size_t                embd_cap = 0, pos_cap = 0, ple_cap = 0, mask_cap = 0;
};

// Optional T=1 decode workspace, also one per MTP verify width. Reuse the metadata arena and gallocr
// backing buffers; allocation assignments are remeasured whenever a graph is rebuilt.
struct Qwen4ExpDecodeWorkspace {
    ggml_context * ctx   = nullptr;
    ggml_gallocr_t alloc = nullptr;
    ggml_backend_sched_t sched = nullptr;   // split mode, verify widths: this graph's own scheduler
    bool planned = false;

    // Stable graph state: T=1 decode, a verify forward of T rows, or an MTP draft
    // rank. The graph is rebuilt only when the fixed attention-span bucket changes. QSA visibility,
    // selection width and pooled-key writes are runtime inputs, including
    // block-completion steps.
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp_emb = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * logical_pos = nullptr; // I32[T]: logical token positions for QSA cell IDs & raw indexer rows
    ggml_tensor * mask = nullptr;     // T=1 dense; verify rows keep their own (row_inputs)
    ggml_tensor * ple_in = nullptr;
    ggml_tensor * hidden_in = nullptr;   // MTP draft rank 0: the trunk hidden rows
    ggml_tensor * kv_row = nullptr;   // I32[T]: the K/V and raw indexer rows written
    ggml_tensor * logits = nullptr;
    ggml_tensor * greedy = nullptr;   // I32[T]: each logits row's argmax, the lowest id on ties (T=1 decode, verify;
                                      // only for a caller that reads row outputs)
    // [top_n, T]: each logits row's top_n largest logits (F32) and their ids (I32), in no order. Built for sampled
    // requests whose sampler can draw from them (sample_logits_top_n); 0 when this graph has none.
    ggml_tensor * top_ids = nullptr;
    ggml_tensor * top_vals = nullptr;
    int top_n = 0;
    ggml_tensor * hidden = nullptr;   // final HC residual, set when an MTP sidecar is loaded
    int64_t kv_bucket = 0;
    int64_t qsa_blocks = -1;  // -1 for dense; fixed score capacity otherwise
    ggml_tensor * qsa_visibility = nullptr;   // F32 [qsa_blocks, T]
    // I32[10, T]. Group t: row t's valid block count, then pooling slot t (the
    // first ceil(T/4) groups): four raw rows, destination row, four M-RoPE positions.
    ggml_tensor * qsa_params = nullptr;
    // QSA over a KVFlash pool (Qwen4ExpCache::pool_qsa): I32 [chunks of max_ctx], each pager chunk's first arena row or
    // -1 when it is not resident; the QSA ids are mapped through it. Null otherwise.
    ggml_tensor * chunk_rows = nullptr;
    int chunk_tokens = 0;
    ggml_tensor * recall_q_row = nullptr;   // I32 [T]: mid-decode ring index into cache.recall_q[fi]
    // Verify: each row's dense span (0 = QSA) and its mask or M-RoPE positions input.
    std::vector<int64_t> row_spans;
    std::vector<ggml_tensor *> row_inputs;
    // Verify: each linear layer's GDN replay log, F32 [2*S_v + 1, H_v, rows], read in place from this graph's buffer
    // by the rollback that follows it (slot-major in a batched verify).
    std::vector<ggml_tensor *> spec_log;
    uint64_t builds = 0;      // smoke-test evidence: metadata addresses can be recycled
    uint64_t replays = 0;
    uint64_t since_build_replays = 0;  // replays since last build (<= 2 may capture HIP/CUDA graphs)
    int qsa_budget = 0;
    int next_pos = -1;
    int max_ctx = 0;
    const Qwen4ExpWeights * model = nullptr;
    ggml_backend_t backend = nullptr;  // owns native captures; must outlive the workspace
    // Split mode: the nodes pinned to the expert device, and the short-batch
    // scheduler allocation this graph owns (see Qwen4ExpCache::split_short_gen).
    // A retained graph is never split again: the scheduler rewrites sources.
    std::vector<ggml_tensor *> expert_nodes;
    uint64_t split_gen = 0;
    // Pinned staging for this graph's asynchronous uploads (sized from its previous forward: host_in_need) and
    // output reads; each transfer through them ends at the forward's wait.
    ggml_backend_buffer_t host_in = nullptr;
    size_t host_in_need = 0;
    ggml_backend_buffer_t host_out = nullptr;
};

struct Qwen4ExpCache;

// The concurrency slots' multi-slot decode graph: a retained decode graph (its context, allocator or own split
// scheduler, logits, hidden rows and shared QSA inputs) plus every slot's inputs. It is replayed while the slots (in
// order) and their attention spans are unchanged; positions, masks, K/V rows and slot ids are runtime inputs.
struct Qwen4ExpBatchedDecodeWorkspace : Qwen4ExpDecodeWorkspace {
    struct GroupInput {
        ggml_tensor * positions = nullptr;   // I32 [4 * n], the group's M-RoPE sections
        ggml_tensor * logical_pos = nullptr; // I32 [n], the group's logical token positions
        int s0 = 0, n = 0;                   // its first row and rows (a decode step: one row per slot)
        // Batched verify: the group's logits rows, their argmax, and with top_n > 0 each row's top_n candidates.
        ggml_tensor * logits = nullptr, * greedy = nullptr, * top_ids = nullptr, * top_vals = nullptr;
    };
    std::vector<GroupInput> groups;
    int rows = 1;   // per slot: 1 for a decode step, the verify width for a batched verify (qwen4exp_verify_batched)
    ggml_tensor * slot_ids = nullptr;            // I32 [n]: each slot's slab of Qwen4ExpSlotStates
    // Per slot: attention mask (dense slots) and I32 [1] K/V row. A batched verify: per group, F16 [max span, rows]
    // with a column per row (null when every row is QSA), and per slot its I32 [rows] K/V rows.
    // Batched decode packs kv_rows into kv_rows_all [n_slots] and dense masks into a ragged 1-D F16 mask_all
    // (0 bytes for QSA slots) so multi-GPU splits stay O(1) well under GGML_SCHED_MAX_SPLIT_INPUTS even at 10 slots.
    std::vector<ggml_tensor *> masks, kv_rows;
    ggml_tensor * kv_rows_all = nullptr;
    ggml_tensor * mask_all = nullptr;
    RaggedSlotMaskLayout mask_layout;
    RaggedSlotMetaStaging meta_staging;
    MoeSplitPlan split_plan;
    // QSA slots (qsa_blocks >= 0): each one's runtime inputs and M-RoPE positions as a stable graph of its `rows` rows
    // has them, views of qsa_params (I32 [10 * rows] per slot), qsa_visibility (each QSA slot's blocks per row in
    // turn) and qsa_positions (I32 [4 * rows] per slot).
    std::vector<Qwen4ExpDecodeWorkspace> slot_qsa;
    ggml_tensor * qsa_positions = nullptr;
    ggml_tensor * qsa_logical_pos = nullptr;     // I32 [rows * n_slots]: logical token positions per QSA slot
    ggml_tensor * qsa_chunk_rows = nullptr;      // pool_qsa: I32 [n_chunks * n_slots], per-slot pager chunk maps
    ggml_tensor * qsa_recall_q_rows = nullptr;   // pool_qsa: I32 [rows * n_slots], per-slot mid-decode recall_q row ids
    std::vector<const Qwen4ExpCache *> caches;   // the slots the graph was built for, in order
    std::vector<int64_t> spans;                  // and their attention spans (< 0: a QSA K/V bucket); verify: per row
    // Reused host scratch for batched decode / verify (cleared with the workspace).
    std::vector<float> scratch_emb;
    std::vector<float> scratch_ple;
    std::vector<int32_t> scratch_i32;
    std::vector<ggml_fp16_t> scratch_mask;
    std::vector<int64_t> scratch_spans;
    std::vector<uint8_t> scratch_qsa_slot;
    std::vector<int32_t> scratch_ple_rows;
    std::vector<uint64_t> scratch_ple_ctx;
    std::vector<std::vector<int32_t>> scratch_ple_next;
    std::vector<float> scratch_qsa_vis, scratch_slot_qsa_vis;
    std::vector<int32_t> scratch_qsa_params, scratch_qsa_i32, scratch_qsa_chunk_rows, scratch_qsa_recall_rows;
    std::vector<int32_t> scratch_slot_qsa_params, scratch_slot_chunk_rows;
};

// Recurrent state of every concurrency slot, stacked per linear layer, so one
// multi-slot decode graph runs each layer's conv and recurrence once for all
// slots (by slot id). A slot cache's ssm_state/conv_state are views of its slab.
struct Qwen4ExpSlotStates {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<ggml_tensor *> ssm;    // [S_v, S_v, H_v, n_slots]
    std::vector<ggml_tensor *> conv;   // [kernel-1, conv_channels, n_slots]
    int n_slots = 0;
};

bool create_qwen4exp_slot_states(ggml_backend_t backend, const Qwen4ExpWeights & w,
                                 int n_slots, Qwen4ExpSlotStates & out);
void free_qwen4exp_slot_states(Qwen4ExpSlotStates & s);

struct Qwen4ExpCache {
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t buf     = nullptr;
    // Split mode: the K/V and indexer rows of the last `remote_layers` full-attention layers live on the expert
    // device, where those layers' attention runs (see Qwen4ExpLayerBuilder::on_cache_device).
    int                   remote_layers  = 0;
    ggml_backend_t        remote_backend = nullptr;   // not owned
    ggml_context *        remote_ctx     = nullptr;
    ggml_backend_buffer_t remote_buf     = nullptr;
    bool remote(int fi) const { return fi >= (int) full_layer_ids.size() - remote_layers; }

    int       max_ctx  = 0;
    int       cur_pos  = 0;
    // High-water marks of rows written since the cache's KV/indexer buffers
    // were last zeroed, so restore_qwen4exp_snapshot clears only the dirty
    // tail instead of the full max_ctx buffer (several GiB at 256K).
    // create_qwen4exp_cache sets them once it has zeroed the buffers; until
    // then every row may be dirty.
    int       kv_dirty_rows        = std::numeric_limits<int>::max();
    int       indexer_dirty_blocks = std::numeric_limits<int>::max();

    // Reusable double-buffered pinned host DMA pipelines for snapshot save and
    // restore on the target backend and optional remote expert backend.
    mutable PinnedTransfer local_transfer;
    mutable PinnedTransfer remote_transfer;

    std::vector<int> full_layer_ids;    // size = 12
    std::vector<int> linear_layer_ids;  // size = 36

    // Full attention: F16 [head_dim, max_ctx, n_head_kv] (flash_attn_ext layout), or [head_dim, pool, n_head_kv]
    // with KVFlash.
    std::vector<ggml_tensor *> attn_k;  // size = n_full
    std::vector<ggml_tensor *> attn_v;
    // KVFlash (--kvflash): the full-attention rows are the pager's pool slots, which positions share as the pager
    // maps them (an evicted chunk pages out to system memory). Null: row p holds position p. A pooled cache attends
    // densely (no QSA indexer rows) and keeps every row on the target. `kvflash_slot_pos` is the position each slot
    // holds (-1: none) as qwen4exp_kvflash_reserve left the map.
    std::unique_ptr<KvFlashPager> kvflash;
    std::vector<int32_t> kvflash_slot_pos;

    // LUCE_Q4_INDEXER_RECALL: the QSA indexer as the KVFlash residency scorer. Under a pool indexer_raw/indexer_k are
    // then allocated too (raw keys position-indexed, attention stays dense). `recall_q` holds the post-RoPE indexer
    // queries [idim, nih, recall_queries] f32 of the last prompt forward, per full-attention layer (the forward sets
    // `recall_capture`; recall_q_n/recall_q_pos0 are what it captured). recall_queries == 0: off.
    std::vector<ggml_tensor *> recall_q;
    int  recall_queries = 0;
    bool recall_capture = false;
    int  recall_q_n = 0, recall_q_pos0 = 0;
    int  decode_recall_n = 0, decode_recall_pos0 = 0;
    // A KVFlash pool with indexer rows at the full context: T=1 decode and verify rows attend through QSA over the
    // resident chunks (the indexer scores every block by position; picks outside the pool are dropped) instead of
    // densely over the pool. Set by the backend (LUCE_Q4_POOL_QSA) where the stable QSA graph is supported.
    bool pool_qsa = false;
    // This prompt forward attends the pool densely despite pool_qsa: the replayed recall tail, whose rows are the
    // question's and persist (QSA there read 512 blocks of the resident pool and lost P2 4/40 on the 14-session gate).
    bool pool_prompt_dense = false;
    ggml_tensor * mtp_k = nullptr;      // MTP draft layer, same layout; null unless created with `mtp`
    ggml_tensor * mtp_v = nullptr;
    ggml_tensor * mtp_prev_hidden = nullptr; // one pending trunk row, for the next prefill chunk's first pair
    int mtp_prev_pos = -1;
    ggml_tensor * mtp_chain_hidden = nullptr; // draft HC residual, never read back between ranks
    ggml_tensor * mtp_chain_ids = nullptr;    // local subset indices; one readback after the chain
    ggml_tensor * mtp_confidence = nullptr;   // optional top-1 score per skippable rank
    Qwen4ExpMtpSkip mtp_skip;
    ggml_backend_buffer_t mtp_ids_host = nullptr;   // pinned destination of that readback
    ggml_backend_event_t  mtp_draft_ev = nullptr;   // stream-only sync for stochastic draft ranks (keeps MtpSideOverlap)
    int mtp_window = 0;                      // smoke/session-only draft attention window; 0=full

    // QSA indexer. indexer_raw holds every token's raw (pre-pool) key, [indexer_head_size, max_ctx] f32;
    // indexer_k holds pooled complete blocks (mean of `ratio` consecutive raw keys, normed and M-RoPE'd at the
    // block start), [indexer_head_size, ceil(max_ctx/ratio)+1] f32 (last row is decode scratch). `indexer_blocks` is the pooled prefix: blocks
    // past it are pooled from indexer_raw the next time QSA runs.
    std::vector<ggml_tensor *> indexer_k;    // size = n_full
    std::vector<ggml_tensor *> indexer_raw;  // size = n_full
    int indexer_blocks = 0;

    // Gated delta net: ssm_state [S_v, S_v, H_v] f32;
    //                  conv_state [kernel-1, conv_channels] f32.
    std::vector<ggml_tensor *> ssm_state;   // size = n_linear
    std::vector<ggml_tensor *> conv_state;
    // Set when the recurrent state above is slab `state_slot` of shared slot states.
    const Qwen4ExpSlotStates * slot_states = nullptr;
    int state_slot = -1;

    // Per-layer embedding (PLE) conv history, one per PLE layer:
    // [ple_hist, hc_dim] f32 where ple_hist = (ple_conv_kernel-1)*ple_ngram_size.
    std::vector<ggml_tensor *> ple_conv_state;
    std::vector<int> ple_layer_ids;

    // Rolling window of the last (ple_ngram_size - 1) token ids, oldest first,
    // for the host-side PLE n-gram hash across decode steps.
    std::vector<int32_t> ple_prev;

    // Multimodal M-RoPE state: 3D prompt positions and post-image decode delta.
    // Empty/zero for text-only sequences.
    Qwen4ExpRopeState rope;

    // Allocated once per cache: the conv and PLE histories after each of the k+1 verify inputs, token-major. Fixed
    // views let rollback enqueue device copies without allocation. The recurrent state keeps no snapshots: a verify
    // reads it in place (spec_slot0 maps the verify onto its own slab) and records each row's GDN replay log
    // (spec_log), from which rollback replays the kept rows onto it.
    int mtp_draft = 1;
    int spec_pos = -1, spec_tokens = 0;
    std::vector<ggml_tensor *> spec_conv;
    using SpecRows = std::array<ggml_tensor *, QWEN4EXP_MTP_MAX_VERIFY>;
    std::vector<SpecRows> spec_conv_rows;
    ggml_tensor * spec_slot0 = nullptr;    // I32 [1] = 0
    std::vector<ggml_tensor *> spec_log;   // the last verify's log per linear layer: its workspace's graph tensors
    ggml_tensor * spec_ple = nullptr;
    SpecRows spec_ple_rows{};
    std::array<std::vector<int32_t>, QWEN4EXP_MTP_MAX_VERIFY> spec_ple_prev;

    // First stable T=1 attention span of the sequence; later spans grow from it in 512-token steps, so a position's
    // span (and its attention numerics) does not depend on which forwards ran before it.
    int64_t kv_bucket_base = 0;

    // Pinned graph-input ring (see Qwen4ExpInputRing).
    Qwen4ExpInputRing input_ring;

    // T=1 decode workspace reuse; the MTP batches rebuilt per call keep their own,
    // and each verify width (index = rows) its retained graph and allocation, as
    // does each MTP draft rank: rank 0 per catch-up width (index = rows), later
    // ranks per rank (index = rank).
    Qwen4ExpDecodeWorkspace decode_workspace, mtp_workspace;
    std::array<Qwen4ExpDecodeWorkspace, QWEN4EXP_MTP_MAX_VERIFY + 1> verify_workspace;
    std::array<Qwen4ExpDecodeWorkspace, QWEN4EXP_MTP_MAX_VERIFY + 1> mtp_catchup_workspace;
    std::array<Qwen4ExpDecodeWorkspace, QWEN4EXP_MTP_MAX_DRAFT + 1> mtp_rank_workspace;

    // Split mode (Qwen4ExpWeights::expert_backend): schedulers over the target,
    // the expert device and the CPU, reused across forwards. Concurrency slots
    // use the first slot's (split_owner): one forward runs at a time, so one
    // prompt chunk's buffers serve every slot, as the chunk planner counts them.
    Qwen4ExpCache *      split_owner       = nullptr;   // not owned; null: this cache's own
    ggml_backend_sched_t split_sched       = nullptr;   // prompt chunks
    ggml_backend_sched_t split_sched_short = nullptr;   // decode and short batches
    uint64_t             split_short_gen   = 0;         // bumped on every short-scheduler allocation
    ggml_backend_t       split_cpu         = nullptr;
};

// `mtp` adds the MTP draft layer's K/V and the verify rollback state (needs a loaded sidecar).
// `slot_states`: the recurrent state is slab `state_slot` of those (allocated by the caller).
// `remote_layers`: the last that many full-attention layers keep their rows on w.expert_backend.
// `kvflash_pool`: a KVFlash pool of that many full-attention rows (a 64-token chunk multiple below max_ctx, no
// remote layers); 0 keeps one row per position.
bool create_qwen4exp_cache(ggml_backend_t backend, const Qwen4ExpWeights & w,
                           int max_ctx, Qwen4ExpCache & out, bool mtp = false,
                           int mtp_draft = 1, // allocate the explicit draft cap once
                           const Qwen4ExpSlotStates * slot_states = nullptr, int state_slot = -1,
                           int remote_layers = 0, int kvflash_pool = 0,
                           // A reinstate after a release of the target device: the expert device's K/V
                           // buffer this cache had, kept there; the remote rows are placed back in it.
                           ggml_backend_buffer_t reuse_remote_buf = nullptr,
                           // LUCE_Q4_INDEXER_RECALL: query capacity (0 = off; see Qwen4ExpCache::recall_q).
                           int recall_queries = 0,
                           ggml_type kv_type = GGML_TYPE_F16, Qwen4ExpMtpSkip skip = {});

void free_qwen4exp_cache(Qwen4ExpCache & c);

void clear_qwen4exp_decode_workspace(Qwen4ExpDecodeWorkspace & workspace);
void clear_qwen4exp_batched_decode_workspace(Qwen4ExpBatchedDecodeWorkspace & workspace);

// Zero the recurrent state, conv history and pooled-block prefix and reset
// cur_pos. KV is left intact: the next sequence overwrites it from position 0.
void reset_qwen4exp_state(ggml_backend_t backend, Qwen4ExpCache & c, bool skip_zero_state = false);

// The full-attention rows a forward reads and writes. Without KVFlash row p holds position p. With KVFlash a forward
// first maps its positions to pool slots, and attention spans at most the pool, behind masks built on the position
// each slot holds; while the context fits the pool the map is the identity, so the spans and masks match the plain
// cache's.
//
// The longest span: the context, or the pool.
int64_t qwen4exp_attn_cap(const Qwen4ExpCache & c);
// The rows a forward over [0, kv_len) attends: kv_len, at most the pool.
int64_t qwen4exp_attn_rows(const Qwen4ExpCache & c, int64_t kv_len);
// The most positions one forward may write (no bound without KVFlash). A KVFlash forward keeps them all resident
// beside the sink chunk, so none of its own chunks is evicted before the graph runs.
int qwen4exp_max_forward_rows(const Qwen4ExpCache & c);
// KVFlash: map positions [pos0, pos0 + n) to slots ahead of the forward that writes them, paging out the least
// recently used chunks as needed. True without KVFlash.
bool qwen4exp_kvflash_reserve(Qwen4ExpCache & c, int pos0, int n);
// The row position `pos` is written to.
int32_t qwen4exp_kv_row(const Qwen4ExpCache & c, int64_t pos);
// The causal mask of the query at position q over the first `cols` rows: 0 where the row holds a position <= q,
// -inf elsewhere.
void qwen4exp_causal_mask(const Qwen4ExpCache & c, ggml_fp16_t * row, int64_t cols, int64_t q);

// Prefix-sized copies, in the memory of the `store` backend they were saved to:
// the device's own, or system memory (create_snapshot_backend). The copies outlive
// the cache they were saved from (a release of the target device frees and rebuilds
// the caches and keeps the snapshots); each strip's live view does not, so nothing
// reads it after the save: the functions below take strip places from the cache
// they are given. No verify scratch is retained.
struct Qwen4ExpSnapshot {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> strips;
    bool mtp = false;   // the source cache has the MTP draft layer: its strips close `strips`
    // State only (drop_qwen4exp_snapshot_rows): `strips` keeps what the position alone determines (recurrent, conv
    // and PLE conv state, the MTP carry row), and a restore takes the K/V, QSA and MTP K/V rows from a deeper
    // whole snapshot of a prompt that extends this one.
    bool state_only = false;
    // KVFlash past the pool: `strips` is the point state alone and the rows stay in the live pager, which a restore
    // truncates to `cur_pos`. Valid only while the live cache extends `tokens` (the backend checks); no disk form.
    bool rows_in_pager = false;
    // Self-contained KVFlash host archive (save_qwen4exp_snapshot(..., capture_pager=true)): owns attn_k/attn_v
    // across the full logical prefix via copy-on-write chunks so any cold slot can restore past the pool.
    std::shared_ptr<KvFlashCowSnapshot> kvflash_snap;
    int cur_pos = 0, indexer_blocks = 0, mtp_prev_pos = -1;
    int64_t kv_bucket_base = 0;
    std::vector<int32_t> ple_prev, tokens;
    std::vector<float> logits;
    Qwen4ExpRopeState rope;
};

// `rows` false: a state-only snapshot's bytes, the same at every length.
// `include_pager` true: size a self-contained KVFlash archive past the pool (cold-slot restore).
size_t qwen4exp_snapshot_bytes(ggml_backend_t store, const Qwen4ExpCache & c, int tokens,
                             size_t * host_bytes = nullptr, bool rows = true,
                             bool include_pager = false);
// Total resident bytes held by a saved snapshot (buffer + any CoW KVFlash archive).
size_t qwen4exp_snapshot_resident_bytes(const Qwen4ExpSnapshot & s);
// True when a snapshot of `c` now would keep its rows in the live pager (KVFlash past the pool, or a relocated
// prefix): it restores only over a live cache that still holds them, never into a cold one.
bool qwen4exp_snapshot_rows_in_pager(const Qwen4ExpCache & c);
// Copy `c`, which lives on `backend`, into a snapshot allocated on `store`. Past a KVFlash pool, `capture_pager`
// false keeps point state alone (`rows_in_pager`, in-place truncate); `capture_pager` true exports a self-contained
// copy-on-write pager archive plus indexer/MTP/point strips for cold-slot restore.
bool save_qwen4exp_snapshot(ggml_backend_t backend, ggml_backend_t store, const Qwen4ExpCache & c,
                            Qwen4ExpSnapshot & s, const Qwen4ExpSnapshot * ancestor = nullptr,
                            bool capture_pager = false);
// Restore into `c`, the cache `s` was saved from or another one with the same trunk layout (a
// concurrency slot resuming another slot's checkpoint). The MTP draft layer's state comes along
// when both caches have the layer; a cache that has it, restored from a snapshot without it, keeps
// no draft state (mtp_prev_pos -1), so its request decodes without drafts. False, with `c`
// untouched, when the layouts differ otherwise or a KVFlash pool cannot hold the snapshot.
// A state-only `s` takes its rows from `rows_from`, a whole snapshot whose tokens extend its own; the restored cache
// is then byte for byte what the whole `s` restored. Without that donor, or when it holds fewer rows or pooled blocks
// than `s`, false with `c` untouched. A donor without the MTP draft layer leaves no draft state, as above.
// `rows_from` is ignored for a whole snapshot.
bool restore_qwen4exp_snapshot(ggml_backend_t backend, const Qwen4ExpSnapshot & s, Qwen4ExpCache & c,
                               const Qwen4ExpSnapshot * rows_from = nullptr,
                               bool skip_live_kv = false,
                               bool refill_pager = true);
// Free the per-position rows of a whole snapshot and keep its point state and host fields (state_only). Rows below
// the position (MTP K/V: below the carry row) and pooled blocks below indexer_blocks are final once written: no
// forward, verify rollback or MTP catch-up writes below them, so a deeper snapshot that continued from this state
// holds the same bytes. `c`: the cache `s` was saved from, or one with its layout. False, with `s` unchanged, when
// `s` is not whole (state-only, or its rows in the pager), does not match `c` or the allocation fails.
bool drop_qwen4exp_snapshot_rows(const Qwen4ExpCache & c, Qwen4ExpSnapshot & s);
void free_qwen4exp_snapshot(Qwen4ExpSnapshot & s);

// The disk session cache's form of a whole snapshot (an OwnedSnapshot in system memory): its buffer as one I8 tensor
// named after the cache's strip layout (qwen4exp_disk_layout), so the disk layout fingerprint separates cache layouts,
// and an I32 tensor "qwen4exp.meta" with the host fields, each strip's place in that buffer, the tokens and the logits
// (lengths in dimension 1). `layout`: the name of the cache `s` was saved from, taken while that cache was allocated
// (a released model keeps its snapshots, not its caches). `s` keeps its own. Empty for an empty or state-only
// snapshot, or without a layout.
std::string qwen4exp_disk_layout(const Qwen4ExpCache & c);
OwnedSnapshot export_qwen4exp_snapshot(const std::string & layout, const Qwen4ExpSnapshot & s);
// The same, handing s's buffer over without a copy when it is system memory; `s` is left empty either way (freed
// after a copy, and when it has no disk form).
OwnedSnapshot take_qwen4exp_snapshot(const std::string & layout, Qwen4ExpSnapshot & s);
// The snapshot in `in`, written by export_qwen4exp_snapshot for a cache with c's layout: checked strip by strip (type
// and bytes) against `c`, then kept on `store`, in `in`'s buffer itself when `store` is system memory (`in` is left
// empty then). False, with `in` and `out` untouched, when it does not fit.
bool import_qwen4exp_snapshot(ggml_backend_t store, const Qwen4ExpCache & c, OwnedSnapshot & in, Qwen4ExpSnapshot & out);

}  // namespace luce::common
