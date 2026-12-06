// PagedKvPool — block-table bookkeeping for paged KV-cache attention.
//
// Splits each sequence's KV cache into fixed-size blocks (vLLM-style) drawn
// from one shared physical pool, so sequences grow in block granularity
// instead of reserving max-context capacity up front. The pool tracks
// indices only — it owns no K/V storage. Callers translate the returned
// block/slot indices into offsets within their own pooled K/V tensors.
//
// The single-request backend consumes sequence() directly; the concurrent
// engines compose this allocator with their own per-slot lifecycle records.
//
// Not thread-safe; callers must serialize access. Pool state is unspecified
// if a std::bad_alloc escapes any call.

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace luce::common {

// Caller-chosen identifier for one inference request (one KV sequence).
using PagedKvRequestId = uint64_t;

// Result code of every pool operation. Any value other than Ok means the
// call left the pool state unchanged.
enum class PagedKvStatus : uint8_t {
    Ok = 0,
    InvalidArgument,         // size argument would overflow the sequence length
    DuplicateRequest,        // acquire() for a request id that is still active
    SequenceSlotsExhausted,  // all max_sequences slots are in use
    BlocksExhausted,         // not enough free physical blocks for the growth
    StaleHandle,             // handle refers to a released or reused slot
};

// Human-readable status name for logs and error messages.
const char * paged_kv_status_string(PagedKvStatus status);

// Ticket for one active sequence. `slot` indexes the pool's internal
// sequence array; `generation` is bumped every time the slot is re-acquired,
// so a handle kept past release() is rejected as StaleHandle instead of
// silently aliasing the slot's next owner.
struct PagedKvSequenceHandle {
    uint32_t slot = std::numeric_limits<uint32_t>::max();
    uint64_t generation = 0;
};

// Cache destination for one appended token.
struct PagedKvWriteSlot {
    uint32_t logical_position = 0;  // 0-based position in the sequence
    uint32_t physical_block = 0;    // block index in the shared pool
    uint32_t block_offset = 0;      // token slot within that block
    // Flat row into the pooled K/V buffer:
    // physical_block * block_size + block_offset.
    uint64_t physical_token_index = 0;
};

// Outcome of append(). On success, `token_count` is the number of appended
// tokens. By default, `write_slots` holds one entry per token in logical
// order. With `only_first_last_slots`, it is empty and `first` and `last`
// hold the range endpoints instead. On failure all slot fields are empty or
// default-valued.
struct PagedKvAppendResult {
    PagedKvStatus status = PagedKvStatus::Ok;
    uint32_t token_count = 0;
    std::vector<PagedKvWriteSlot> write_slots;
    PagedKvWriteSlot first;
    PagedKvWriteSlot last;

    explicit operator bool() const { return status == PagedKvStatus::Ok; }
};

// Copy of one sequence's bookkeeping state, as returned by sequence().
struct PagedKvSequenceSnapshot {
    uint32_t kv_seq_len = 0;
    std::vector<uint32_t> block_table;
    // Physical blocks held for future append() calls by this sequence. They
    // are not visible in block_table until append consumes them.
    uint32_t reserved_block_count = 0;
};

// Allocator front-end: hands out sequence slots and physical block indices.
class PagedKvPool {
public:
    // Sentinel stored in logical block_table entries paged out by KVFlash.
    static constexpr uint32_t kEvictedBlock = std::numeric_limits<uint32_t>::max();
    // `block_size` is the number of tokens per physical block. Throws
    // std::invalid_argument if any dimension is zero or the total token
    // capacity (physical_block_count * block_size) overflows uint32_t.
    explicit PagedKvPool(uint32_t physical_block_count,
                         uint32_t max_sequences,
                         uint32_t block_size);

    uint32_t block_size() const { return block_size_; }
    uint32_t physical_block_count() const { return physical_block_count_; }
    // Admission capacity: a concurrent engine sizes its slot table from this.
    uint32_t max_sequences() const {
        return static_cast<uint32_t>(sequences_.size());
    }
    uint32_t active_sequence_count() const {
        return static_cast<uint32_t>(request_to_slot_.size());
    }
    // Blocks that are neither appended nor reserved by an active sequence.
    uint32_t free_block_count() const {
        return static_cast<uint32_t>(free_blocks_.size());
    }
    // Physical blocks held solely by prefix-cache pins (no active sequence
    // currently references them), immediately reclaimable on unpin.
    uint32_t pinned_only_block_count() const {
        return pinned_only_blocks_;
    }
    // How many blocks in `blocks` would immediately become free if one pin
    // reference were released from each (no active sequence ref, pin ref == 1).
    uint32_t reclaimable_on_unpin(const std::vector<uint32_t> & blocks) const;
    // How many blocks in `blocks` are currently pinned-only (no active
    // sequence ref, pin ref >= 1). Exceeds reclaimable_on_unpin when another
    // pin also references the same blocks.
    uint32_t pinned_only_in(const std::vector<uint32_t> & blocks) const;
    // Total references (active sequences + prefix pins) holding `block`.
    uint32_t block_refcount(uint32_t block) const {
        return block < physical_block_count_
            ? seq_refcounts_[block] + pin_refcounts_[block] : 0;
    }
    bool is_block_shared(uint32_t block) const {
        return block_refcount(block) > 1;
    }
    bool is_block_pinned(uint32_t block) const {
        return block < physical_block_count_ && pin_refcounts_[block] > 0;
    }

    // Evict `count` sealed logical blocks starting at `first_lb`: releases
    // sequence refs (preserving shared/pinned blocks) and marks entries with
    // `kEvictedBlock`. Caller must copy out any dirty KV before evicting.
    PagedKvStatus evict_logical_blocks(PagedKvSequenceHandle handle,
                                       uint32_t first_lb, uint32_t count);

    // Restore `count` evicted logical blocks starting at `first_lb`: allocates
    // fresh physical blocks (or re-attaches still-pinned `shared_reattach[i]`
    // blocks zero-copy) and writes the resulting physical IDs to `out_blocks`.
    PagedKvStatus restore_logical_blocks(PagedKvSequenceHandle handle,
                                         uint32_t first_lb, uint32_t count,
                                         std::vector<uint32_t> & out_blocks,
                                         const uint32_t * shared_reattach = nullptr);

    // Truncate sequence logical length back to `new_tokens` (e.g. Think-Rewind),
    // releasing all blocks strictly beyond `blocks_for_tokens(new_tokens)`.
    PagedKvStatus truncate_logical_blocks(PagedKvSequenceHandle handle,
                                          uint32_t new_tokens);

    // Seed an empty sequence to `logical_tokens` allocating physical blocks ONLY
    // where `resident_mask[lb] != 0` and marking all other logical blocks with
    // `kEvictedBlock` (used by KVFlash bounded prefix-cache restore).
    PagedKvStatus seed_evicted_prefix(PagedKvSequenceHandle handle,
                                      uint32_t logical_tokens,
                                      const std::vector<uint8_t> & resident_mask,
                                      std::vector<uint32_t> & out_block_table);

    // Claim a free sequence slot for `request_id`. The new sequence starts
    // empty; no blocks are allocated until append().
    PagedKvStatus acquire(PagedKvRequestId request_id,
                          PagedKvSequenceHandle & out_handle);

    // Claim a sequence slot and atomically reserve enough physical blocks for
    // `token_capacity` future tokens. The logical sequence still starts empty;
    // append() moves reserved blocks into its visible block table as needed.
    // On any status failure, no slot or block is consumed and `out_handle` is
    // unchanged. This is the admission primitive for chunked prompt prefill:
    // once it succeeds, another sequence cannot strand this prompt halfway
    // through by consuming the remainder of its capacity.
    PagedKvStatus acquire_reserved(PagedKvRequestId request_id,
                                   uint32_t token_capacity,
                                   PagedKvSequenceHandle & out_handle);

    // Atomically ensure an active sequence owns enough appended plus reserved
    // blocks to cover `token_capacity` logical tokens. This does not advance
    // kv_seq_len or expose new block-table entries; append() consumes the
    // private reservation later. Existing excess capacity is retained. On a
    // status failure no block moves and the sequence is unchanged.
    PagedKvStatus reserve_capacity(PagedKvSequenceHandle handle,
                                   uint32_t token_capacity);

    // Advance kv_seq_len by `token_count`, allocating new blocks as needed.
    // By default return every appended token's cache destination; when
    // `only_first_last_slots` is true, return only the range endpoints to
    // avoid materializing one slot per token. All-or-nothing: on failure
    // (stale handle, length overflow, BlocksExhausted) no state changes.
    // `token_count == 0` returns Ok with no slots.
    PagedKvAppendResult append(PagedKvSequenceHandle handle,
                              uint32_t token_count,
                              bool only_first_last_slots = false);

    // Zero-alloc variant of append() writing flat physical rows and newly
    // entered blocks into caller-owned scratch vectors (preserving capacity).
    PagedKvStatus append_rows_into(PagedKvSequenceHandle handle,
                                   uint32_t token_count,
                                   std::vector<int64_t> & out_rows,
                                   std::vector<int32_t> & out_new_blocks,
                                   int & out_first_new_block);

    // Reverse the most recent `token_count` appended rows. Pages made
    // invisible by the rewind stay owned as private reservations, so the
    // same append receives the same physical rows on retry. On failure the
    // sequence is unchanged.
    PagedKvStatus rollback_append(PagedKvSequenceHandle handle,
                                  uint32_t token_count);

    // Return every block and reset the stored length, retaining the sequence
    // identity/slot. Used only after an engine has preserved the KV payload.
    // The same handle may then reserve/append remapped pages for restoration.
    PagedKvStatus clear(PagedKvSequenceHandle handle);

    // Return the sequence's blocks and slot to the pool; the handle (and
    // any copy of it) becomes stale.
    PagedKvStatus release(PagedKvSequenceHandle handle);

    // Drop every sequence and reclaim all blocks. Every outstanding handle
    // becomes stale.
    void reset();

    // Copy one sequence's current length and block table.
    PagedKvStatus sequence(PagedKvSequenceHandle handle,
                           PagedKvSequenceSnapshot & out_sequence) const;

    // Return appended plus reserved blocks without copying the block table.
    PagedKvStatus owned_block_count(PagedKvSequenceHandle handle,
                                    uint32_t & out_count) const;

    // Return how many of this sequence's appended + reserved blocks are held
    // exclusively by this sequence (seq_refcount == 1 && pin_refcount == 0),
    // i.e. the exact number of physical blocks that clear()/release() will
    // immediately return to the global free list.
    PagedKvStatus exclusive_block_count(PagedKvSequenceHandle handle,
                                        uint32_t & out_count) const;

    // Pin the leading `full_block_count` complete blocks of an active sequence
    // (must satisfy full_block_count <= kv_seq_len / block_size) so their
    // physical KV pages stay immutable and resident for zero-copy sharing.
    PagedKvStatus pin_prefix_blocks(PagedKvSequenceHandle handle,
                                    uint32_t full_block_count,
                                    std::vector<uint32_t> & out_blocks);

    // Pin specific already-allocated physical blocks (e.g. quarantine source
    // pages when a GPU stream fails to drain). All-or-nothing: every block
    // must currently hold at least one sequence or pin reference. Release via
    // `unpin_prefix_blocks()`.
    PagedKvStatus pin_physical_blocks(const std::vector<uint32_t> & blocks);

    // Release one pin reference from each physical block in `blocks`, returning
    // any block whose total refcount reaches zero to the free list.
    PagedKvStatus unpin_prefix_blocks(const std::vector<uint32_t> & blocks);

    // Seed an empty sequence with `token_count` prefix tokens whose leading
    // `shared_block_count` full physical blocks are shared zero-copy from
    // `shared_blocks` (each must already be live/pinned). Any partial tail
    // block receives a private physical block (copy-on-write isolation).
    PagedKvStatus seed_shared_prefix(PagedKvSequenceHandle handle,
                                     const uint32_t * shared_blocks,
                                     uint32_t shared_block_count,
                                     uint32_t token_count);

private:
    // Bookkeeping for one sequence slot. `generation` survives release so
    // the next acquire on this slot invalidates old handles.
    struct SequenceState {
        PagedKvRequestId request_id = 0;
        uint64_t generation = 0;
        uint32_t kv_seq_len = 0;
        bool active = false;
        std::vector<uint32_t> block_table;
        // LIFO stack of blocks removed by rollback_append(). Blocks are pushed
        // in reverse logical order, so append() pops the original allocation
        // order and reproduces the same physical rows on retry.
        std::vector<uint32_t> retry_blocks;
        // Min-heap of blocks promised to this sequence but not yet made
        // visible by append(). Reserved blocks are excluded from the global
        // free list and returned by release()/reset().
        std::vector<uint32_t> reserved_blocks;
        uint32_t evicted_block_count = 0;
    };

    // Blocks needed to hold `token_count` tokens (ceiling division).
    uint32_t blocks_for_tokens(uint32_t token_count) const;

    // StaleHandle when the slot is out of range, inactive, or from an older
    // generation.
    PagedKvStatus validate(PagedKvSequenceHandle handle) const;

    // Grow `sequence` to own `required_blocks` blocks (no-op if it already
    // does). All-or-nothing on BlocksExhausted.
    PagedKvStatus extend_block_table(SequenceState & sequence,
                                     uint32_t required_blocks);

    // Move exactly `additional_blocks` globally free blocks into a sequence's
    // private reservation. Caller must preflight availability.
    void take_reserved_blocks(SequenceState & sequence,
                              uint32_t additional_blocks);

    // Allocate one lowest-index free physical block with seq refcount = 1.
    uint32_t take_free_block();
    void add_seq_ref(uint32_t block);
    void release_seq_ref(uint32_t block);
    void add_pin_ref(uint32_t block);
    void release_pin_ref(uint32_t block);

    // Take the lowest free index off `free_list`, which must be non-empty.
    static uint32_t take_lowest(std::vector<uint32_t> & free_list);
    // Return one index to `free_list`.
    static void give_back(std::vector<uint32_t> & free_list, uint32_t index);
    // Refill `free_list` with every index in [0, count).
    static void refill(std::vector<uint32_t> & free_list, uint32_t count);

    uint32_t block_size_ = 0;
    uint32_t physical_block_count_ = 0;
    std::vector<SequenceState> sequences_;
    // Min-heaps (std::greater) used as lowest-index-first free lists, so a
    // released index is handed out again before any higher untouched one. A
    // heap keeps release at O(k log n) in the blocks actually returned, where
    // a sorted vector would re-sort the whole pool on every teardown. Their
    // capacities are fixed at construction, so reset/release do not allocate.
    // Contract: a fresh or reset() pool allocates physical blocks in ascending
    // order, which Qwen35Backend::begin_paged_sequence relies on for its
    // dense-prefill endpoint check.
    std::vector<uint32_t> free_sequence_slots_;
    std::vector<uint32_t> free_blocks_;
    // Per-physical-block reference counts split by active sequences vs.
    // external prefix-cache pins. A block is in `free_blocks_` iff both are 0.
    std::vector<uint32_t> seq_refcounts_;
    std::vector<uint32_t> pin_refcounts_;
    uint32_t pinned_only_blocks_ = 0;
    std::unordered_map<PagedKvRequestId, uint32_t> request_to_slot_;
};

// The number of consecutive physical blocks in `blocks` starting at index
// `first` (each one past the previous), at most `block_count - first`.
inline std::size_t contiguous_block_run(const std::vector<uint32_t> & blocks,
                                        std::size_t first,
                                        std::size_t block_count) {
    std::size_t run = 1;
    while (first + run < block_count &&
           (uint64_t)blocks[first + run] == (uint64_t)blocks[first + run - 1] + 1) {
        ++run;
    }
    return run;
}

}  // namespace luce::common
