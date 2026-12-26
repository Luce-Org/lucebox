#include "deepseek4_batch_engine.h"

#include "deepseek4_backend.h"
#include "deepseek4_dspark.h"
#include "deepseek4_page_layout.h"
#include "deepseek4_residual_dump.h"
#include "deepseek4_snapshot.h"
#include "deepseek4_spec_sampling.h"
#include "common/dspark_head.h"
#include "common/model_backend.h"
#include "common/sampler.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace luce::common {

namespace {
constexpr DeepSeek4SnapshotAux kPagedAux{nullptr, 0, nullptr, 0};

std::vector<PagedKvTensor> ds4_paged_kv_planes(const DeepSeek4PagedCache & cache) {
    std::vector<PagedKvTensor> planes;
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        for (ggml_tensor * tensor : {layer.comp_kv, layer.index_comp_kv}) {
            if (tensor) planes.push_back({tensor, 0,
                (DS4_PAGE_TOKENS / layer.ratio) * tensor->nb[1]});
        }
    }
    return planes;
}
} // namespace

DeepSeek4BatchEngine::DeepSeek4BatchEngine(
        DeepSeek4Backend & backend, PagedKvPool & pool, int max_ctx,
        uint32_t table_stride)
    : b_(backend), pool_(pool), slots_(pool, max_ctx),
      offload_(slots_, pool, backend.backend_, ds4_paged_kv_planes(backend.paged_cache_)),
      stride_(table_stride),
      host_tables_((size_t)pool.max_sequences() * table_stride, -1),
      slot_has_images_((size_t)pool.max_sequences(), 0),
      gpu_prefix_pins_(ModelBackend::kMaxSlots),
      restored_kv_checkpoint_((size_t)pool.max_sequences(), -1),
      restored_kv_tokens_((size_t)pool.max_sequences(), 0),
      restored_kv_generation_((size_t)pool.max_sequences(), 0),
      capture_events_((size_t)pool.max_sequences()),
      slot_spec_((size_t)pool.max_sequences()) {}

DeepSeek4BatchEngine::~DeepSeek4BatchEngine() {
    unpin_all_gpu_prefixes();
    if (raw_rb_buf_) {
        if (b_.backend_) ggml_backend_synchronize(b_.backend_);
        ggml_backend_buffer_free(raw_rb_buf_);
        raw_rb_buf_ = nullptr;
        raw_rb_base_ = nullptr;
    }
}

bool DeepSeek4BatchEngine::token_is_eos(int32_t token) const {
    return deepseek4_is_eos_tok(token, b_.w_);
}

StepPlanLimits DeepSeek4BatchEngine::step_plan_limits(
        int decode_rows) const {
    // The gathered graph accepts at most DEEPSEEK4_MAX_PAGED_SEQUENCES
    // independent sequences (bounded to MoeStreamedMailbox::kMaxTokens when
    // streamed experts are active). A live decoder owns one row. Streamed or
    // non-staggered hybrid placements keep one prompt token per lane; resident
    // V4.1 hybrid placements use batched paged MLA + grouped compressor kernels
    // to prefill up to 16 rows for a lone prompt or 8 rows per concurrent prompt
    // (total <= DEEPSEEK4_MAX_GATHERED_ROWS).
    const int max_sequences = deepseek4_max_paged_sequences(
        b_.moe_hybrid_ && b_.moe_hybrid_->streams_cold_experts());
    const int available = std::max(0, max_sequences - decode_rows);
    if (b_.moe_hybrid_ &&
        (b_.moe_hybrid_->streams_cold_experts() || !b_.w_.hc_staggered_pre)) {
        return {available, 1, available, 1};
    }
    const int rows = std::max(0, DEEPSEEK4_MAX_GATHERED_ROWS - decode_rows);
    const int sequences = std::min(available, rows);
    auto count_gathered_prompts = [&]() {
        int prompts = 0;
        for (int slot = 0; slot < slots_.slot_count(); ++slot) {
            if (!slots_.is_prefilling(slot)) continue;
            const bool staging = std::any_of(
                pending_images_.begin(), pending_images_.end(),
                [slot](const PendingImage & p) { return p.slot == slot; });
            if (!staging) ++prompts;
        }
        return prompts;
    };
    if (b_.moe_hybrid_) {
        const int prompts = count_gathered_prompts();
        const int prompt_rows = (prompts == 1)
            ? std::min(16, rows)
            : std::min(8, rows);
        return {sequences, prompt_rows, rows, /*prefill_allocation_quantum=*/4};
    }
    int prompt_rows = 4;
    if (decode_rows == 0 && count_gathered_prompts() == 1) {
        prompt_rows = std::min(16, rows);
    }
    return {sequences, prompt_rows, rows, /*prefill_allocation_quantum=*/4};
}

BatchEngine::AdmitResult DeepSeek4BatchEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_text(request_id, prompt, sampler, {});
}

BatchEngine::AdmitResult DeepSeek4BatchEngine::admit_text(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const std::vector<int> & restore_points) {
    AdmitResult result = admit_slot(request_id, prompt, sampler);
    if (result.status == AdmitResult::Status::admitted &&
        !stage_text_prompt(request_id, result.slot, prompt, restore_points) &&
        !slots_.is_active(result.slot)) {
        result.status = AdmitResult::Status::failed;
        result.slot = -1;
        result.error = "text prompt could not be staged";
    }
    return result;
}

int DeepSeek4BatchEngine::compute_staged_prefix(
        const std::vector<int32_t> & prompt,
        const std::vector<int> & restore_points,
        int start,
        std::vector<int> & cuts) const {
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    int prefix = int(prompt.size()) - 1;
    // A chunk ends at every restore point, as in the one-request prefill, so
    // the chunks after a restore are the ones a cold prefill of the prompt
    // runs. A point closer than a layer-major chunk to the one kept before it
    // is skipped: that depends only on the points before it, which the prompt
    // shares with the one whose checkpoint it restores.
    cuts.clear();
    for (int point : restore_points) {
        if (point < prefix && point - (cuts.empty() ? 0 : cuts.back()) >= min_rows) cuts.push_back(point);
    }
    cuts.erase(cuts.begin(), std::lower_bound(cuts.begin(), cuts.end(), start + min_rows));
    // Rows too few for a chunk after the last cut go to the gathered prefill
    // with the last token.
    const int last = cuts.empty() ? start : cuts.back();
    if (prefix - last < min_rows) prefix = last;
    return prefix;
}

bool DeepSeek4BatchEngine::stage_text_prompt(
        uint64_t request_id, int slot, const std::vector<int32_t> & prompt,
        const std::vector<int> & restore_points, const DeepSeek4Snapshot * from,
        const DeepSeek4Snapshot * rows_from) {
    // Short prompts prefill in the gathered batch; staging pays off once a
    // prompt spans many sixteen-row (one-row on the hybrid path) steps.
    constexpr int kMinStagedTextTokens = 64;
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    std::vector<int> cuts;
    const int prefix = compute_staged_prefix(
        prompt, restore_points, from ? from->cur_pos : 0, cuts);
    if (!b_.text_staging_available() || (!from && int(prompt.size()) < kMinStagedTextTokens) ||
        prefix < min_rows || prompt.size() > size_t(b_.cache_.max_ctx) || staging_in_flight(slot)) {
        return false;
    }
    PendingImage pending;
    pending.slot = slot;
    pending.staged.request_id = request_id;
    pending.staged.prompt = prompt;
    pending.staged.prefix = prefix;
    pending.staged.cuts = std::move(cuts);
    if (b_.shared_text_staging()) {
        if (!b_.image_staging_cache(0)) return false;
        if (shared_staging_busy()) {
            if (from != nullptr) return false;
            pending.staged.staging = nullptr;
            pending.staged.deferred_start = true;
        } else {
            pending.staged.staging = b_.image_staging_cache(0);
        }
    } else {
        pending.staged.staging = b_.image_staging_cache(slot);
    }
    if (!pending.staged.deferred_start) {
        trim_decode_graphs_if_low_vram(prefix);
        if (!pending.staged.staging || !b_.begin_staged_prefill(pending.staged, from, rows_from)) {
            return false;  // nothing seeded yet: the gathered prefill still works
        }
    }
    BatchSlotManager::PrefillChunk seeded = slots_.seed_restored_prefix(slot, prefix);
    bool ok = seeded.ok && seeded.rows.size() == size_t(prefix);
    for (size_t i = 0; ok && i < seeded.new_blocks.size(); ++i) {
        ok = set_block(slot, seeded.first_new_block + int(i), seeded.new_blocks[i]);
    }
    if (!ok) {
        retire(slot);  // partially seeded: the request cannot continue
        return false;
    }
    pending_images_.push_back(std::move(pending));
    return true;
}

BatchEngine::AdmitResult DeepSeek4BatchEngine::admit_slot(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    using AdmitStatus = AdmitResult::Status;
    AdmitResult result = slots_.admit(request_id, prompt, sampler);
    while (short_of_blocks(result) && evict_one_gpu_prefix()) {
        result = slots_.admit(request_id, prompt, sampler);
    }
    if (result.status != AdmitStatus::admitted) return result;
    if (result.slot < 0 || result.slot >= slots_.slot_count()) {
        result.status = AdmitStatus::failed;
        result.error = "invalid DeepSeek4 serving slot";
        return result;
    }
    std::fill_n(host_tables_.data() + (size_t)result.slot * stride_,
                stride_, -1);
    reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)result.slot);
    reset_restored_kv_slot(result.slot);
    reset_slot_spec(result.slot);
    slots_.slot(result.slot).pending_capture = {};
    return result;
}

bool DeepSeek4BatchEngine::supports_images() const {
    return b_.image_capable_ && b_.vision_ && b_.cache_.buf;
}

BatchEngine::AdmitResult DeepSeek4BatchEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images,
        const PrefixStorePlan * prefix_plan) {
    (void)prefix_plan;
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    // Image blocks prefill whole (V4's attend bidirectionally; V4.1's carry
    // the image router bias and Engram mask), which the 16-row gathered graph
    // cannot run. Admission claims a slot, starts the image encode and seeds
    // the slot with every prompt token but the last; later steps prefill that
    // prefix into the slot's staging cache (one shared layer-major pass at a
    // time, or one chunk at a time on a heterogeneous placement), copy it into
    // the paged slot, and the last (text) token then prefills in the batch,
    // yielding the first sampled token as usual.
    const int prefix = int(prompt.size()) - 1;
    if (!supports_images() || prefix < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ||
        prompt.size() > size_t(b_.cache_.max_ctx)) {
        refused.error = "image support or prompt length is invalid";
        return refused;
    }
    // Claim the slot before encoding: a busy pool defers the request and
    // retries it, and encoding first would rerun the encoder on every retry.
    AdmitResult result = admit_slot(request_id, prompt, sampler);
    if (result.status != AdmitResult::Status::admitted) return result;
    if (staging_in_flight(result.slot)) {
        // The slot's staging cache still belongs to a pass in flight (its
        // previous request retired mid-pass): retry after the pass.
        retire(result.slot);
        result.status = AdmitResult::Status::busy;
        result.slot = -1;
        result.error = "image staging cache is still in use";
        return result;
    }
    PendingImage pending;
    pending.slot = result.slot;
    pending.staged.images = images;
    pending.staged.request_id = request_id;
    pending.staged.prompt = prompt;
    pending.staged.prefix = prefix;
    pending.staged.staging = b_.image_staging_cache(result.slot);
    std::string error;
    bool ok = pending.staged.staging && b_.encode_image_request(prompt, images, error) &&
              b_.begin_staged_prefill(pending.staged);
    BatchSlotManager::PrefillChunk seeded;
    if (ok) {
        seeded = slots_.seed_restored_prefix(result.slot, prefix);
        ok = seeded.ok && seeded.rows.size() == size_t(prefix);
    }
    for (size_t i = 0; ok && i < seeded.new_blocks.size(); ++i) {
        ok = set_block(result.slot, seeded.first_new_block + int(i), seeded.new_blocks[i]);
    }
    if (!ok) {
        retire(result.slot);
        refused.error = !error.empty() ? error : !pending.staged.error.empty() ? pending.staged.error
            : "image request could not be staged";
        return refused;
    }
    slot_has_images_[size_t(result.slot)] = 1;
    pending_images_.push_back(std::move(pending));
    return result;
}

bool DeepSeek4BatchEngine::supports_prefix_store() const {
    return (b_.text_staging_available() || b_.paged_cache_.buf != nullptr) &&
           b_.snap_backend_ != nullptr;
}

size_t DeepSeek4BatchEngine::estimate_prefix_store_bytes(int tokens) const {
    return supports_prefix_store() ? b_.staged_checkpoint_bytes(tokens) : 0;
}

bool DeepSeek4BatchEngine::prefix_checkpoint_restorable(PrefixStoreRef ref) const {
    const int index = checkpoint_index(ref);
    if (index < 0) return false;
    const auto & aux = b_.snapshot_aux_[index];
    const DeepSeek4Snapshot & snap = b_.snapshots_[index];
    return aux.used && snap.ctx && snap.buf && snap.cur_pos == ref.tokens;
}

int DeepSeek4BatchEngine::checkpoint_index(PrefixStoreRef ref) const {
    if (!ref.valid() || ref.id > (uint64_t)DeepSeek4Backend::PREFIX_SLOTS) return -1;
    return static_cast<int>(ref.id - 1);
}

void DeepSeek4BatchEngine::unpin_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (!pin.blocks.empty()) {
        pool_.unpin_prefix_blocks(pin.blocks);
        pin.blocks.clear();
    }
    pin.tokens = 0;
    pin.last_use = 0;
    pin.snapshot_generation = 0;
}

const DeepSeek4BatchEngine::GpuPinnedPrefix * DeepSeek4BatchEngine::live_gpu_prefix(int index) {
    if (index < 0 || static_cast<size_t>(index) >= gpu_prefix_pins_.size()) return nullptr;
    const GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pin.blocks.empty() || pin.tokens <= 0) return nullptr;
    const auto & aux = b_.snapshot_aux_[index];
    const DeepSeek4Snapshot & snap = b_.snapshots_[index];
    if (!aux.used || pin.snapshot_generation != aux.gen || snap.state_only) {
        unpin_gpu_prefix(index);
        return nullptr;
    }
    return &pin;
}

bool DeepSeek4BatchEngine::pin_gpu_prefix(int index, int slot, int tokens) {
    if (!b_.paged_cache_.buf || index < 0 || index == ModelBackend::kMaxSlots - 1 ||
        static_cast<size_t>(index) >= gpu_prefix_pins_.size()) {
        return false;  // Never pin without paged cache or for disk staging slot 63.
    }
    unpin_gpu_prefix(index);
    const uint32_t full_blocks = static_cast<uint32_t>(std::max(0, tokens)) / pool_.block_size();
    if (full_blocks == 0) return false;
    GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(index)];
    if (pool_.pin_prefix_blocks(slots_.slot(slot).handle, full_blocks,
                                pin.blocks) != PagedKvStatus::Ok) {
        return false;
    }
    pin.tokens = tokens;
    pin.last_use = ++gpu_prefix_clock_;
    pin.snapshot_generation = b_.snapshot_aux_[index].gen;
    return true;
}

void DeepSeek4BatchEngine::unpin_all_gpu_prefixes() {
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        unpin_gpu_prefix(static_cast<int>(i));
    }
}

bool DeepSeek4BatchEngine::evict_one_gpu_prefix(int skip_index) {
    if (pool_.pinned_only_block_count() == 0) return false;
    int victim = -1;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    int shared_victim = -1;
    uint64_t oldest_shared = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < gpu_prefix_pins_.size(); ++i) {
        if (static_cast<int>(i) == skip_index) continue;
        const GpuPinnedPrefix & pin = gpu_prefix_pins_[i];
        if (pin.blocks.empty()) continue;
        if (pool_.reclaimable_on_unpin(pin.blocks) > 0) {
            if (victim < 0 || pin.last_use < oldest) {
                oldest = pin.last_use;
                victim = static_cast<int>(i);
            }
        } else if (victim < 0 && pool_.pinned_only_in(pin.blocks) > 0) {
            // Fallback when multiple pins cover the exact same pinned-only
            // blocks (pin_refcount >= 2): peel the oldest one so a subsequent
            // eviction pass can free them.
            if (shared_victim < 0 || pin.last_use < oldest_shared) {
                oldest_shared = pin.last_use;
                shared_victim = static_cast<int>(i);
            }
        }
    }
    const int chosen = victim >= 0 ? victim : shared_victim;
    if (chosen < 0) return false;
    unpin_gpu_prefix(chosen);
    return true;
}

bool DeepSeek4BatchEngine::short_of_blocks(const AdmitResult & result) const {
    if (result.status != AdmitResult::Status::busy) return false;
    bool free_slot = false;
    for (int i = 0; i < slots_.slot_count(); ++i) {
        if (!slots_.is_active(i)) free_slot = true;
        else if (slots_.slot(i).parked()) return false;
    }
    return free_slot;
}

void DeepSeek4BatchEngine::reset_restored_kv_slot(int slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= restored_kv_checkpoint_.size()) return;
    restored_kv_checkpoint_[static_cast<size_t>(slot)] = -1;
    restored_kv_tokens_[static_cast<size_t>(slot)] = 0;
    restored_kv_generation_[static_cast<size_t>(slot)] = 0;
}

void DeepSeek4BatchEngine::invalidate_restored_kv_checkpoint(int checkpoint, int also_slot) {
    for (size_t s = 0; s < restored_kv_checkpoint_.size(); ++s) {
        if (restored_kv_checkpoint_[s] == checkpoint || static_cast<int>(s) == also_slot) {
            restored_kv_checkpoint_[s] = -1;
            restored_kv_tokens_[s] = 0;
            restored_kv_generation_[s] = 0;
        }
    }
}

void DeepSeek4BatchEngine::on_snapshot_changed(int index) {
    unpin_gpu_prefix(index);
    invalidate_restored_kv_checkpoint(index);
}

const DeepSeek4Snapshot * DeepSeek4BatchEngine::active_restored_base_snap(
        int slot, int target_tokens) const {
    if (slot < 0 || static_cast<size_t>(slot) >= restored_kv_checkpoint_.size()) return nullptr;
    const int anc = restored_kv_checkpoint_[static_cast<size_t>(slot)];
    const int anc_tok = restored_kv_tokens_[static_cast<size_t>(slot)];
    const uint64_t anc_gen = restored_kv_generation_[static_cast<size_t>(slot)];
    if (anc < 0 || anc >= DeepSeek4Backend::PREFIX_SLOTS ||
        anc == ModelBackend::kMaxSlots - 1 || anc_tok <= 0 || anc_gen == 0 ||
        anc_tok > target_tokens) {
        return nullptr;
    }
    const auto & aux = b_.snapshot_aux_[anc];
    const DeepSeek4Snapshot & snap = b_.snapshots_[anc];
    if (!aux.used || aux.gen != anc_gen || !snap.ctx || !snap.buf ||
        snap.state_only || snap.cur_pos <= 0 || snap.cur_pos > anc_tok) {
        return nullptr;
    }
    return &snap;
}

bool DeepSeek4BatchEngine::sync_slot_table(int slot) {
    if (slot < 0 || slot >= slots_.slot_count()) return false;
    PagedKvSequenceSnapshot seq;
    if (pool_.sequence(slots_.slot(slot).handle, seq) != PagedKvStatus::Ok ||
        seq.block_table.size() > stride_) {
        return false;
    }
    int32_t * dst = host_tables_.data() + static_cast<size_t>(slot) * stride_;
    std::fill_n(dst, stride_, -1);
    for (size_t i = 0; i < seq.block_table.size(); ++i) {
        dst[i] = static_cast<int32_t>(seq.block_table[i]);
    }
    return true;
}

void DeepSeek4BatchEngine::discard_prefix_store(PrefixStoreRef ref) {
    const int index = checkpoint_index(ref);
    if (index < 0) return;
    const DeepSeek4Snapshot & snap = b_.snapshots_[index];
    // Allow cleanup when snapshots_[index] was already detached by disk
    // eviction (snap.ctx == nullptr), while still protecting a live newer
    // checkpoint with a different token count from a stale discard.
    if (snap.ctx && snap.cur_pos != ref.tokens) return;
    on_snapshot_changed(index);
    if (snap.ctx && snap.cur_pos == ref.tokens) {
        b_.snapshot_free(index);
    }
}

size_t DeepSeek4BatchEngine::estimate_prefix_state_bytes(int tokens) const {
    if (!supports_prefix_store() || tokens <= 0) return 0;
    const size_t base = b_.staged_checkpoint_state_bytes();
    const size_t clamped = static_cast<size_t>(std::min(tokens, std::max(0, max_context())));
    return base ? (base + clamped * sizeof(int32_t)) : 0;
}

bool DeepSeek4BatchEngine::drop_prefix_kv(PrefixStoreRef ref) {
    const int index = checkpoint_index(ref);
    if (index < 0) return false;
    DeepSeek4Snapshot & snap = b_.snapshots_[index];
    const auto & aux = b_.snapshot_aux_[index];
    if (!aux.used || !snap.ctx || !snap.buf || snap.cur_pos != ref.tokens) return false;
    // Compaction allocates the replacement state-only ggml buffer before freeing
    // the full buffer; check live headroom before allocating.
    const size_t state_buf_bytes = b_.staged_checkpoint_state_bytes();
    const size_t spare = b_.live_snapshot_spare_bytes();
    if (spare != SIZE_MAX && state_buf_bytes > spare) {
        return false;
    }
    if (!deepseek4_snapshot_drop_rows(snap)) return false;
    on_snapshot_changed(index);
    return true;
}

size_t DeepSeek4BatchEngine::offload_host_bytes() const {
    size_t total = static_cast<size_t>(offload_.pinned_transfer_bytes());
    for (int s = 0; s < slots_.slot_count(); ++s) {
        total += offload_.state(s).bytes;
    }
    return total;
}

void DeepSeek4BatchEngine::append_live_slots(
        std::vector<ModelBackend::MemoryReport::LiveSlot> & out) const {
    const int cap = max_context();
    for (int i = 0; i < slots_.slot_count(); ++i) {
        const bool busy = slots_.is_active(i);
        out.push_back({i, busy, busy ? slots_.slot(i).cur_pos : 0, cap});
    }
}

BatchEngine::AdmitResult DeepSeek4BatchEngine::admit_with_prefix(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const PrefixStorePlan & plan) {
    if (!plan.restore.valid()) {
        AdmitResult result = admit_text(request_id, prompt, sampler, plan.restore_points);
        if (result.status == AdmitResult::Status::admitted &&
            arm_followup_capture(result.slot, plan.capture, 0)) {
            result.prefix_store.capture = plan.capture;
        }
        return result;
    }

    const int restore_index = checkpoint_index(plan.restore);
    const DeepSeek4Snapshot * snap =
        restore_index >= 0 ? &b_.snapshots_[restore_index] : nullptr;
    const auto * aux =
        restore_index >= 0 ? &b_.snapshot_aux_[restore_index] : nullptr;
    // Disk-adopted snapshots carry aux.has_tokens == false; accept them when
    // the snapshot buffer and position match (matching Qwen35BatchEngine).
    const bool matches = snap && aux && aux->used && snap->ctx && snap->buf &&
        plan.restore.tokens > 0 && plan.restore.tokens < static_cast<int>(prompt.size()) &&
        snap->cur_pos == plan.restore.tokens &&
        (!aux->has_tokens ||
         (aux->tokens.size() == static_cast<size_t>(plan.restore.tokens) &&
          std::equal(aux->tokens.begin(), aux->tokens.end(), prompt.begin())));

    // A state-only checkpoint takes its rows from the deeper one the plan
    // names, which must hold a prompt that extends it.
    int kv_index = -1;
    const DeepSeek4Snapshot * rows_snap = nullptr;
    if (matches && snap->state_only && plan.restore_kv.valid()) {
        kv_index = checkpoint_index(plan.restore_kv);
        if (kv_index >= 0 && kv_index != restore_index) {
            const DeepSeek4Snapshot & ksnap = b_.snapshots_[kv_index];
            const auto & kaux = b_.snapshot_aux_[kv_index];
            if (kaux.used && ksnap.ctx && ksnap.buf && !ksnap.state_only &&
                ksnap.cur_pos >= plan.restore.tokens &&
                ksnap.cur_pos == plan.restore_kv.tokens &&
                (!kaux.has_tokens ||
                 (kaux.tokens.size() == static_cast<size_t>(plan.restore_kv.tokens) &&
                  static_cast<size_t>(plan.restore.tokens) <= kaux.tokens.size() &&
                  std::equal(prompt.begin(), prompt.begin() + plan.restore.tokens,
                             kaux.tokens.begin())))) {
                rows_snap = &ksnap;
            }
        }
    }
    const bool can_restore = matches && (!snap->state_only || rows_snap != nullptr);

    // Resolve L1 GPU prefix pin before admission so we reserve only private blocks.
    int pin_src_idx = -1;
    uint32_t pre_shared_blocks = 0;
    if (can_restore) {
        const uint32_t block_sz = pool_.block_size();
        const uint32_t full_blocks = static_cast<uint32_t>(plan.restore.tokens) / block_sz;
        if (full_blocks > 0) {
            const GpuPinnedPrefix * p = live_gpu_prefix(restore_index);
            if (p && p->tokens == plan.restore.tokens && p->blocks.size() >= full_blocks) {
                pin_src_idx = restore_index;
                pre_shared_blocks = std::min(full_blocks, static_cast<uint32_t>(p->blocks.size()));
            }
            if (pin_src_idx < 0 && rows_snap && kv_index >= 0) {
                p = live_gpu_prefix(kv_index);
                if (p && p->tokens >= plan.restore.tokens && p->blocks.size() >= full_blocks) {
                    pin_src_idx = kv_index;
                    pre_shared_blocks = std::min(full_blocks, static_cast<uint32_t>(p->blocks.size()));
                }
            }
        }
    }

    AdmitResult result = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    while (short_of_blocks(result) && evict_one_gpu_prefix(pin_src_idx)) {
        result = slots_.admit(request_id, prompt, sampler, pre_shared_blocks);
    }
    if (short_of_blocks(result) && pin_src_idx >= 0) {
        // Only drop the target pin when unpinning it would strictly free more
        // blocks than sharing saves.
        const uint32_t reclaimable = pool_.reclaimable_on_unpin(
            gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)].blocks);
        if (reclaimable > pre_shared_blocks) {
            unpin_gpu_prefix(pin_src_idx);
            pin_src_idx = -1;
            pre_shared_blocks = 0;
            result = slots_.admit(request_id, prompt, sampler, 0);
        }
    }
    if (result.status != AdmitResult::Status::admitted) return result;
    const int slot = result.slot;
    if (slot < 0 || slot >= slots_.slot_count()) {
        result.status = AdmitResult::Status::failed;
        result.slot = -1;
        result.error = "invalid DeepSeek4 serving slot";
        return result;
    }
    std::fill_n(host_tables_.data() + static_cast<size_t>(slot) * stride_, stride_, -1);
    reset_deepseek4_paged_slot(b_.paged_cache_, static_cast<uint32_t>(slot));
    reset_restored_kv_slot(slot);
    reset_slot_spec(slot);
    slots_.slot(slot).pending_capture = {};

    std::vector<int> staged_cuts;
    const int staged_prefix = b_.text_staging_available()
        ? compute_staged_prefix(prompt, plan.restore_points, plan.restore.tokens, staged_cuts)
        : 0;
    DeepSeek4Cache * staging_cache = b_.shared_text_staging()
        ? b_.image_staging_cache(0)
        : b_.image_staging_cache(slot);
    const bool want_staged = can_restore &&
        b_.text_staging_available() &&
        prompt.size() <= static_cast<size_t>(b_.cache_.max_ctx) &&
        (staged_prefix > plan.restore.tokens || b_.paged_cache_.buf == nullptr) &&
        staging_cache != nullptr;
    if (want_staged && (staging_in_flight(slot) || shared_staging_busy())) {
        // Restoring into staging needs the staging cache, still in use by another request.
        retire(slot);
        result.status = AdmitResult::Status::busy;
        result.slot = -1;
        result.error = "staging cache is still in use";
        return result;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool restored = false;
    uint32_t shared_blocks_used = 0;
    std::string restore_err;
    if (can_restore) {
        if (want_staged) {
            // Path B — Staged-Suffix Restore.
            PendingImage pending;
            pending.slot = slot;
            pending.staged.request_id = request_id;
            pending.staged.prompt = prompt;
            pending.staged.prefix = staged_prefix;
            pending.staged.cuts = std::move(staged_cuts);
            pending.staged.staging = staging_cache;

            BatchSlotManager::PrefillChunk seeded;
            if (pin_src_idx >= 0 && pre_shared_blocks > 0) {
                GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)];
                seeded = slots_.seed_shared_prefix(
                    slot, pin.blocks.data(), pre_shared_blocks, staged_prefix);
                if (seeded.ok) {
                    shared_blocks_used = pre_shared_blocks;
                    pin.last_use = ++gpu_prefix_clock_;
                }
            } else {
                seeded = slots_.seed_restored_prefix(slot, staged_prefix);
            }
            bool ok = seeded.ok && slots_.slot(slot).cur_pos == staged_prefix &&
                      sync_slot_table(slot);
            if (ok) {
                trim_decode_graphs_if_low_vram(staged_prefix);
                if (shared_blocks_used > 0) {
                    reset_deepseek4_cache(*pending.staged.staging);
                    pending.staged.staging->prefill_mode = PrefillAttentionMode::Sparse;
                    pending.staged.staging->max_request_images = b_.cfg_.max_request_images;
                    pending.staged.done = pending.staged.restored = 0;
                    const int skip_tokens = static_cast<int>(shared_blocks_used * pool_.block_size());
                    ok = export_deepseek4_paged_blocks_to_staging(
                             b_.paged_cache_,
                             host_tables_.data() + static_cast<size_t>(slot) * stride_, stride_,
                             0, shared_blocks_used,
                             *pending.staged.staging, restore_err) &&
                         deepseek4_snapshot_restore(
                             *snap, *pending.staged.staging, rows_snap, b_.backend_,
                             /*skip_prefix_tokens=*/skip_tokens,
                             &b_.w_.compress_ratios);
                    if (ok) {
                        pending.staged.done = pending.staged.restored = snap->cur_pos;
                    }
                } else {
                    ok = b_.begin_staged_prefill(pending.staged, snap, rows_snap);
                }
            }
            if (ok) {
                pending.imported_blocks = shared_blocks_used;
                if (shared_blocks_used == 0 &&
                    restore_index != ModelBackend::kMaxSlots - 1 &&
                    !snap->state_only) {
                    pending.restore_pin_index = restore_index;
                    pending.restore_pin_tokens = plan.restore.tokens;
                    pending.restore_pin_gen = aux->gen;
                }
                pending_images_.push_back(std::move(pending));
                restored = true;
            }
        } else {
            // Path A — Direct Paged Restore (zero staging copy).
            BatchSlotManager::PrefillChunk seeded;
            if (pin_src_idx >= 0 && pre_shared_blocks > 0) {
                GpuPinnedPrefix & pin = gpu_prefix_pins_[static_cast<size_t>(pin_src_idx)];
                seeded = slots_.seed_shared_prefix(
                    slot, pin.blocks.data(), pre_shared_blocks, plan.restore.tokens);
                if (seeded.ok) {
                    shared_blocks_used = pre_shared_blocks;
                    pin.last_use = ++gpu_prefix_clock_;
                }
            } else {
                seeded = slots_.seed_restored_prefix(slot, plan.restore.tokens);
            }
            bool ok = seeded.ok && slots_.slot(slot).cur_pos == plan.restore.tokens &&
                      sync_slot_table(slot);
            if (ok) {
                ok = restore_deepseek4_paged_slot(
                    *snap, rows_snap, b_.paged_cache_, static_cast<uint32_t>(slot),
                    host_tables_.data() + static_cast<size_t>(slot) * stride_, stride_,
                    shared_blocks_used, restore_err);
            }
            if (ok) {
                if (shared_blocks_used == 0 &&
                    restore_index != ModelBackend::kMaxSlots - 1 &&
                    !snap->state_only) {
                    (void)pin_gpu_prefix(restore_index, slot, plan.restore.tokens);
                }
                restored = true;
            }
        }
    }
    const uint64_t elapsed_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count());
    if (restored) {
        const int kv_src_idx = (snap->state_only && kv_index >= 0) ? kv_index : restore_index;
        if (kv_src_idx >= 0 && kv_src_idx != ModelBackend::kMaxSlots - 1 &&
            !b_.snapshots_[kv_src_idx].state_only &&
            b_.snapshot_aux_[kv_src_idx].used) {
            restored_kv_checkpoint_[static_cast<size_t>(slot)] = kv_src_idx;
            restored_kv_tokens_[static_cast<size_t>(slot)] = plan.restore.tokens;
            restored_kv_generation_[static_cast<size_t>(slot)] = b_.snapshot_aux_[kv_src_idx].gen;
        }
        result.prefix_store.restored = plan.restore;
        const size_t total_blocks =
            (static_cast<size_t>(plan.restore.tokens) + pool_.block_size() - 1) / pool_.block_size();
        std::fprintf(stderr,
            "[parallel-pc] restored checkpoint=%llu seq_slot=%d tokens=%d "
            "shared_blocks=%u/%zu staged=%d time_ms=%.1f\n",
            (unsigned long long)plan.restore.id, slot, plan.restore.tokens,
            shared_blocks_used, total_blocks, want_staged ? 1 : 0,
            elapsed_us / 1000.0);
    } else {
        // A payload holding other tokens is a newer capture's: keep it.
        if (matches) discard_prefix_store(plan.restore);
        retire(slot);
        result = admit_text(request_id, prompt, sampler, plan.restore_points);
        result.prefix_store.invalidated = plan.restore;
    }
    result.prefix_store.restore_attempted = true;
    result.prefix_store.restore_elapsed_us = elapsed_us;
    if (restored && arm_followup_capture(result.slot, plan.capture, plan.restore.tokens)) {
        result.prefix_store.capture = plan.capture;
    }
    return result;
}

bool DeepSeek4BatchEngine::arm_followup_capture(
        int slot, PrefixCaptureTicket ticket, int restored_tokens) {
    if (slot < 0 || slot >= slots_.slot_count() || !ticket.valid() ||
        checkpoint_index(ticket.checkpoint) < 0) {
        return false;
    }
    const int cut = ticket.checkpoint.tokens;
    if (PendingImage * pending = pending_image(slot)) {
        DeepSeek4StagedPrefill & staged = pending->staged;
        if (staged.images) return false;
        if (cut > staged.done && cut <= staged.prefix) {
            if (cut != staged.prefix &&
                !std::binary_search(staged.cuts.begin(), staged.cuts.end(), cut)) {
                return false;
            }
            pending->capture = ticket;
            return true;
        }
        // Cut lies past the staged prefix (in the gathered suffix tail).
        const BatchSlot & seq = slots_.slot(slot);
        if (cut > restored_tokens && cut > staged.prefix && cut <= seq.prompt_len) {
            slots_.slot(slot).pending_capture = ticket;
            return true;
        }
        return false;
    }
    if (!slots_.is_prefilling(slot) || slot_has_images_[static_cast<size_t>(slot)]) {
        return false;
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (cut <= restored_tokens || cut <= seq.cur_pos || cut > seq.prompt_len) {
        return false;
    }
    slots_.slot(slot).pending_capture = ticket;
    return true;
}

bool DeepSeek4BatchEngine::slot_committed_history(
        int slot, std::vector<int32_t> & out) const {
    out.clear();
    if (slot < 0 || slot >= slots_.slot_count() || !slots_.is_active(slot) ||
        slot_has_images_[static_cast<size_t>(slot)] || staging_in_flight(slot)) {
        return false;
    }
    for (const auto & pending : pending_images_) {
        if (pending.slot == slot) return false;
    }
    const BatchSlot & seq = slots_.slot(slot);
    if (seq.parked() || !seq.staged_tokens.empty() ||
        seq.cur_pos <= 0 || seq.cur_pos > static_cast<int>(seq.sample_history.size())) {
        return false;
    }
    out.assign(seq.sample_history.begin(),
               seq.sample_history.begin() + seq.cur_pos);
    return true;
}

PrefixStoreEvent DeepSeek4BatchEngine::capture_slot_prefix(
        int slot, PrefixCaptureTicket ticket) {
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const int cp_idx = checkpoint_index(ticket.checkpoint);
    const int tokens = ticket.checkpoint.tokens;
    std::vector<int32_t> history;
    if (!ticket.valid() || cp_idx < 0 || !b_.snap_backend_ ||
        !slot_committed_history(slot, history) ||
        history.size() != static_cast<size_t>(tokens)) {
        event.error = "invalid prefix capture boundary";
        return event;
    }
    // candidate is allocated before snapshots_[cp_idx] is replaced and moved
    // into displaced_snapshots_[cp_idx], so guard against the full allocation.
    const size_t need_bytes = b_.staged_checkpoint_bytes(tokens);
    const size_t spare = b_.live_snapshot_spare_bytes();
    if (spare != SIZE_MAX && need_bytes > spare) {
        std::fprintf(stderr,
            "[parallel-pc] headroom guard skipped checkpoint=%llu tokens=%d need=%zu spare=%zu\n",
            (unsigned long long)ticket.checkpoint.id, tokens, need_bytes, spare);
        event.error = "prefix checkpoint headroom exhausted";
        return event;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const DeepSeek4Snapshot * base_snap = active_restored_base_snap(slot, tokens);
    if (base_snap == &b_.snapshots_[cp_idx]) base_snap = nullptr;
    DeepSeek4Snapshot candidate;
    if (!deepseek4_snapshot_save_paged(
            b_.w_, b_.paged_cache_, static_cast<uint32_t>(slot),
            host_tables_.data() + static_cast<size_t>(slot) * stride_, stride_,
            tokens, b_.snap_backend_, candidate, &kPagedAux, base_snap)) {
        free_deepseek4_snapshot(candidate);
        event.elapsed_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
        event.error = "prefix checkpoint could not be saved";
        return event;
    }
    try {
        history.shrink_to_fit();
    } catch (const std::bad_alloc &) {
        free_deepseek4_snapshot(candidate);
        event.error = "prefix checkpoint out of memory";
        return event;
    }
    // Transactional swap: preserve displaced payload for disk eviction.
    using std::swap;
    free_deepseek4_snapshot(b_.displaced_snapshots_[cp_idx]);
    swap(candidate, b_.snapshots_[cp_idx]);
    if (candidate.ctx) {
        swap(candidate, b_.displaced_snapshots_[cp_idx]);
    }
    free_deepseek4_snapshot(candidate);
    auto & aux = b_.snapshot_aux_[cp_idx];
    std::vector<float>().swap(aux.last_logits);
    std::vector<float>().swap(aux.spec_feat_window);
    aux.tokens = std::move(history);
    aux.has_tokens = true;
    aux.has_images = false;
    aux.gen = b_.next_snap_gen_++;
    aux.used = true;
    on_snapshot_changed(cp_idx);
    (void)pin_gpu_prefix(cp_idx, slot, tokens);
    if (cp_idx != ModelBackend::kMaxSlots - 1 &&
        slot >= 0 && static_cast<size_t>(slot) < restored_kv_checkpoint_.size()) {
        restored_kv_checkpoint_[static_cast<size_t>(slot)] = cp_idx;
        restored_kv_tokens_[static_cast<size_t>(slot)] = tokens;
        restored_kv_generation_[static_cast<size_t>(slot)] = aux.gen;
    }
    event.status = PrefixStoreEvent::Status::saved;
    event.elapsed_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count());
    event.bytes = (b_.snapshots_[cp_idx].buf
        ? ggml_backend_buffer_get_size(b_.snapshots_[cp_idx].buf) : 0) +
        aux.tokens.capacity() * sizeof(int32_t);
    std::fprintf(stderr,
        "[parallel-pc] saved checkpoint=%llu seq_slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
        (unsigned long long)ticket.checkpoint.id, slot, tokens, event.bytes,
        event.elapsed_us / 1000.0);
    return event;
}

void DeepSeek4BatchEngine::save_capture(PendingImage & pending) {
    DeepSeek4StagedPrefill & staged = pending.staged;
    const PrefixCaptureTicket ticket = pending.capture;
    pending.capture = {};
    PrefixStoreEvent event;
    event.ticket = ticket;
    event.status = PrefixStoreEvent::Status::failed;
    const auto t0 = std::chrono::steady_clock::now();
    const int tokens = ticket.checkpoint.tokens;
    const int cp_idx = checkpoint_index(ticket.checkpoint);
    if (cp_idx < 0 || !b_.snap_backend_ ||
        staged.done != tokens || staged.staging->cur_pos != tokens) {
        event.error = "staged prefill did not stop at the capture cut";
    } else {
        // candidate is allocated before snapshots_[cp_idx] is replaced and moved
        // into displaced_snapshots_[cp_idx], so guard against the full allocation.
        const size_t need_bytes = b_.staged_checkpoint_bytes(tokens);
        const size_t spare = b_.live_snapshot_spare_bytes();
        if (spare != SIZE_MAX && need_bytes > spare) {
            std::fprintf(stderr,
                "[parallel-pc] headroom guard skipped checkpoint=%llu tokens=%d need=%zu spare=%zu\n",
                (unsigned long long)ticket.checkpoint.id, tokens, need_bytes, spare);
            event.error = "prefix checkpoint headroom exhausted";
        } else {
            ggml_backend_synchronize(b_.backend_);
            const DeepSeek4Snapshot * base_snap = active_restored_base_snap(pending.slot, tokens);
            if (base_snap == &b_.snapshots_[cp_idx]) base_snap = nullptr;
            DeepSeek4Snapshot candidate;
            if (!deepseek4_snapshot_save(*staged.staging, b_.snap_backend_, candidate,
                                         &kPagedAux, b_.backend_, base_snap)) {
                free_deepseek4_snapshot(candidate);
                event.error = "prefix checkpoint could not be saved";
            } else {
                std::vector<int32_t> new_tokens;
                bool tokens_ok = false;
                try {
                    new_tokens.assign(staged.prompt.begin(), staged.prompt.begin() + tokens);
                    new_tokens.shrink_to_fit();
                    tokens_ok = true;
                } catch (const std::bad_alloc &) {
                    free_deepseek4_snapshot(candidate);
                    event.error = "prefix checkpoint out of memory";
                }
                if (tokens_ok) {
                    using std::swap;
                    free_deepseek4_snapshot(b_.displaced_snapshots_[cp_idx]);
                    swap(candidate, b_.snapshots_[cp_idx]);
                    if (candidate.ctx) {
                        swap(candidate, b_.displaced_snapshots_[cp_idx]);
                    }
                    free_deepseek4_snapshot(candidate);
                    auto & aux = b_.snapshot_aux_[cp_idx];
                    std::vector<float>().swap(aux.last_logits);
                    std::vector<float>().swap(aux.spec_feat_window);
                    aux.tokens = std::move(new_tokens);
                    aux.has_tokens = true;
                    aux.has_images = false;
                    aux.gen = b_.next_snap_gen_++;
                    aux.used = true;
                    on_snapshot_changed(cp_idx);
                    // Import sealed blocks [imported_blocks..cut/block_size) into paged_cache_
                    // BEFORE pinning them as an L1 GPU prefix (never pin uninitialized blocks).
                    const uint32_t full_cut_blocks =
                        static_cast<uint32_t>(std::max(0, tokens)) / pool_.block_size();
                    if (b_.paged_cache_.buf && full_cut_blocks > pending.imported_blocks) {
                        std::string imp_err;
                        if (import_deepseek4_paged_blocks(
                                *staged.staging, pending.imported_blocks, full_cut_blocks,
                                b_.paged_cache_,
                                host_tables_.data() + static_cast<size_t>(pending.slot) * stride_,
                                stride_, imp_err)) {
                            pending.imported_blocks = full_cut_blocks;
                        } else {
                            std::fprintf(stderr,
                                "[parallel-pc] staged block import skipped before pin slot=%d [%u..%u): %s\n",
                                pending.slot, pending.imported_blocks, full_cut_blocks,
                                imp_err.c_str());
                        }
                    }
                    if (b_.paged_cache_.buf && full_cut_blocks > 0 &&
                        full_cut_blocks <= pending.imported_blocks) {
                        (void)pin_gpu_prefix(cp_idx, pending.slot, tokens);
                    }
                    if (cp_idx != ModelBackend::kMaxSlots - 1 &&
                        pending.slot >= 0 &&
                        static_cast<size_t>(pending.slot) < restored_kv_checkpoint_.size()) {
                        restored_kv_checkpoint_[static_cast<size_t>(pending.slot)] = cp_idx;
                        restored_kv_tokens_[static_cast<size_t>(pending.slot)] = tokens;
                        restored_kv_generation_[static_cast<size_t>(pending.slot)] = aux.gen;
                    }
                    event.status = PrefixStoreEvent::Status::saved;
                    event.bytes = (b_.snapshots_[cp_idx].buf
                        ? ggml_backend_buffer_get_size(b_.snapshots_[cp_idx].buf) : 0) +
                        aux.tokens.capacity() * sizeof(int32_t);
                }
            }
        }
    }
    event.elapsed_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count());
    if (event.status == PrefixStoreEvent::Status::saved) {
        std::fprintf(stderr, "[parallel-pc] saved checkpoint=%llu seq_slot=%d tokens=%d bytes=%zu time_ms=%.1f\n",
                     (unsigned long long)ticket.checkpoint.id, pending.slot, tokens, event.bytes,
                     event.elapsed_us / 1000.0);
    }
    capture_events_[static_cast<size_t>(pending.slot)] = std::move(event);
}

void DeepSeek4BatchEngine::report_captures(std::vector<PrefillOutput> & outputs) {
    for (PrefillOutput & out : outputs) {
        PrefixStoreEvent & event = capture_events_[size_t(out.slot)];
        if (!event.attempted() || out.status == PrefillOutput::Status::failed) continue;
        out.prefix_store = std::move(event);
        event = {};
    }
}

DeepSeek4BatchEngine::PendingImage * DeepSeek4BatchEngine::pending_image(int slot) {
    for (auto & pending : pending_images_) {
        if (pending.slot == slot) return &pending;
    }
    return nullptr;
}

bool DeepSeek4BatchEngine::staging_in_flight(int slot) const {
    if (!staged_pass_) return false;
    for (const auto & member : staged_pass_->members) {
        if (member.slot == slot) return true;
    }
    return false;
}

bool DeepSeek4BatchEngine::shared_staging_busy() const {
    if (!b_.shared_text_staging()) return false;
    for (const auto & pending : pending_images_) {
        if (pending.staged.staging != nullptr) return true;
    }
    return false;
}

namespace {
constexpr int kHybridStagedRowsWithDecode = 8192;
constexpr int kHybridStagedRowsWithoutDecode = 16000;
// A prompt or context this long gets the decode graphs and pools cleared
// before its prefill and after it retires.
constexpr int kLongStagedPromptTokens = 4096;
// A prompt staging this many rows gets the decode and verify graphs retired
// before its first chunk (deepseek4_step_layer_range's bulk prefill cleanup,
// which runs only for a chunk this wide at position 0).
constexpr int kBulkPrefillRows = 512;
}  // namespace

void DeepSeek4BatchEngine::trim_decode_graphs_if_low_vram(int rows) {
    // Staged prefill chunks need ~250-500 MiB of temporary GPU workspace on top
    // of persistent caches and the DSpark drafter; release cached paged decode
    // graphs and trim the HIP temporary pool when free VRAM is below 4.0 GiB.
    if (!b_.backend_ || rows < 256) return;
    if (ggml_backend_dev_t dev = ggml_backend_get_device(b_.backend_)) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        if (free_b < ((size_t) 4 << 30)) {
            b_.release_paged_decode_graphs();
        }
    }
}

void DeepSeek4BatchEngine::advance_pending_images(bool decoding, bool idle) {
    if (b_.staged_text_uses_chunks() || b_.staged_images_use_chunks()) {
        // If text prompts share one staging cache, promote the next queued
        // prompt into it once the previous holder has finished and released it.
        if (b_.shared_text_staging() && !shared_staging_busy()) {
            for (auto & pending : pending_images_) {
                DeepSeek4StagedPrefill & staged = pending.staged;
                if (staged.finished() || !staged.deferred_start || staged.images) continue;
                staged.staging = b_.image_staging_cache(0);
                staged.deferred_start = false;
                trim_decode_graphs_if_low_vram(staged.prefix);
                if (!staged.staging || !b_.begin_staged_prefill(staged, nullptr, nullptr)) {
                    if (staged.error.empty()) staged.error = "staged prefill failed to start";
                    staged.staging = nullptr;
                }
                break;
            }
        }
        // Heterogeneous placement or a V4.1 model (see
        // staged_pass_supported()): stage one bounded chunk of the oldest
        // pending prompt that can run per step, so live decoders wait for at
        // most one chunk rather than the whole prompt. An image prompt whose
        // next image is still encoding lets the next pending prompt go first.
        const int rows = decoding ? kHybridStagedRowsWithDecode : kHybridStagedRowsWithoutDecode;
        bool ran = false;
        const DeepSeek4StagedPrefill * waiting_image = nullptr;
        for (auto & pending : pending_images_) {
            DeepSeek4StagedPrefill & staged = pending.staged;
            if (staged.finished() || !staged.staging) continue;
            const bool image = bool(staged.images);
            if (image ? !b_.staged_images_use_chunks() : !b_.staged_text_uses_chunks()) continue;
            if (!b_.staged_chunk_ready(staged, rows)) {
                if (!waiting_image) waiting_image = &staged;
                continue;
            }
            std::string error;
            if (staged.done == staged.restored && staged.prefix - staged.done >= kBulkPrefillRows) {
                b_.prepare_staged_prefill(*staged.staging);
            }
            if (staged.done == staged.restored && staged.prefix >= kLongStagedPromptTokens) {
                // The decode graphs cached for other slots' histories (about
                // 1 GiB once a lane is long) must not hold the memory this
                // prompt's prefill arenas need.
                b_.release_paged_decode_graphs();
            } else {
                trim_decode_graphs_if_low_vram(staged.prefix - staged.done);
            }
            const auto t0 = std::chrono::steady_clock::now();
            const int before = staged.done;
            // Each heterogeneous chunk pays a large fixed cost (every cold
            // expert's weights are read once per call), so chunks stay wide:
            // measured 306 rows in 3.2 s against 1842 rows in 7.7 s.
            if (!b_.run_staged_chunk(staged, rows, error)) {
                // Intentionally terminal: the slot already holds the prompt
                // as seeded rows, and a failure of this path (scratch or
                // expert allocation) would most likely recur in the gathered
                // prefill of the same rows. The request fails cleanly and its
                // slot is released.
                staged.error = error.empty() ? "staged prefill failed" : error;
            } else if (staged.done >= staged.prefix) {
                std::fprintf(stderr, "[deepseek4] staged %s prefill slot %d: %d rows, last chunk %d rows %.0f ms\n",
                             image ? "image" : "text", pending.slot, staged.prefix, staged.done - before,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count());
            }
            ran = true;
            break;
        }
        // Nothing else to run: wait briefly for the encoder instead of
        // spinning the scheduler.
        if (!ran && idle && waiting_image) b_.wait_staged_ready(*waiting_image, rows, 20);
    }
    if (!staged_pass_ && !pending_images_.empty()) {
        std::vector<DeepSeek4StagedPrefill *> items;
        std::vector<int> slots;
        // Image blocks take the budget first: a long text prompt must not
        // hold co-pending image staging back for its whole prefill.
        for (int text = 0; text < 2; ++text) {
            for (auto & pending : pending_images_) {
                if (pending.staged.finished() || bool(pending.staged.images) == bool(text)) continue;
                if (text && b_.staged_text_uses_chunks()) continue;
                if (!text && b_.staged_images_use_chunks()) continue;
                items.push_back(&pending.staged);
                slots.push_back(pending.slot);
            }
        }
        auto staged = std::make_unique<StagedPass>();
        std::vector<int> rows;
        if (items.empty()) {
            // Nothing for the shared pass this step.
        } else if (b_.begin_staged_pass(items, decoding ? DS4_STAGED_PREFILL_ROWS_PER_STEP
                                                        : DS4_STAGED_PREFILL_ROWS_WITHOUT_DECODE,
                                        staged->pass, rows)) {
            for (size_t k = 0; k < items.size(); ++k) {
                if (rows[k] > 0) staged->members.push_back(
                    {slots[k], items[k]->images, items[k]->staging, items[k]->request_id, rows[k]});
            }
            staged->started = std::chrono::steady_clock::now();
            staged_pass_ = std::move(staged);
        } else if (idle) {
            // Nothing ready and nothing else to run: wait briefly for the
            // encoder instead of spinning the scheduler.
            b_.wait_staged_ready(*items.front(), DS4_STAGED_PREFILL_ROWS_PER_STEP, 20);
        }
    }
    if (staged_pass_) {
        // With live decoders, only a slice of the pass's layers: they then
        // decode after each slice instead of waiting for the whole pass.
        StagedPass & staged = *staged_pass_;
        std::string error;
        const bool ok = staged.pass.run_layers(
            decoding ? DS4_STAGED_PREFILL_LAYERS_PER_STEP : b_.w_.n_layer, error);
        ++staged.slices;
        if (!ok || staged.pass.done()) {
            int rows = 0;
            for (const auto & member : staged.members) {
                rows += member.rows;
                PendingImage * pending = pending_image(member.slot);
                // A member that retired (or whose slot now holds another
                // request) is skipped, and its deferred shared staging scratch is released now.
                if (!pending || pending->staged.request_id != member.request_id) {
                    if (member.staging && b_.shared_text_staging()) {
                        b_.release_staged_prefill_scratch(*member.staging);
                    }
                    continue;
                }
                if (ok) pending->staged.done += member.rows;
                else pending->staged.error = error.empty() ? "staged prefill failed" : error;
            }
            std::fprintf(stderr, "[deepseek4] staged prefill pass: %zu requests, %d rows, %d slices, %.0f ms\n",
                         staged.members.size(), rows, staged.slices,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - staged.started).count());
            staged_pass_.reset();
        }
    }
    // A shared pass still in flight keeps its members' staging caches; any
    // other request's can be released between its slices (each slice builds
    // its graphs anew, and the pass's hidden state is its own buffer).
    const auto in_staged_pass = [&](const PendingImage & pending) {
        if (!staged_pass_) return false;
        for (const auto & member : staged_pass_->members) {
            if (member.slot == pending.slot && member.request_id == pending.staged.request_id) return true;
        }
        return false;
    };
    for (auto & pending : pending_images_) {
        DeepSeek4StagedPrefill & staged = pending.staged;
        if (!staged.staging) continue;
        if (!staged.error.empty()) {
            // Failed: its arenas go now (the slot is failed when planned),
            // or once the shared pass holding them completes.
            if (!in_staged_pass(pending)) {
                b_.release_staged_prefill_scratch(*staged.staging);
                staged.staging = nullptr;
            }
            continue;
        }
        if (pending.capture.valid() && staged.done >= pending.capture.checkpoint.tokens) {
            save_capture(pending);
        }
        if (staged.done < staged.prefix) continue;
        if (!import_deepseek4_paged_slot(
                *staged.staging, staged.prefix, b_.paged_cache_, uint32_t(pending.slot),
                host_tables_.data() + size_t(pending.slot) * stride_, stride_, staged.error,
                /*skip_blocks=*/pending.imported_blocks) &&
            staged.error.empty()) {
            staged.error = "staged image prefill could not be copied into the paged slot";
        } else if (staged.error.empty()) {
            if (pending.restore_pin_index >= 0) {
                const int pin_idx = pending.restore_pin_index;
                const int pin_tok = pending.restore_pin_tokens;
                const uint64_t pin_gen = pending.restore_pin_gen;
                pending.restore_pin_index = -1;
                pending.restore_pin_tokens = 0;
                pending.restore_pin_gen = 0;
                if (pin_idx < DeepSeek4Backend::PREFIX_SLOTS &&
                    b_.snapshot_aux_[pin_idx].used &&
                    b_.snapshot_aux_[pin_idx].gen == pin_gen &&
                    !b_.snapshots_[pin_idx].state_only) {
                    (void)pin_gpu_prefix(pin_idx, pending.slot, pin_tok);
                }
            }
            if (!staged.captured_features.empty() && spec_active()) {
                const int feat_row = b_.spec_drafter_->n_target_layers * b_.w_.n_embd;
                if (feat_row > 0 && staged.captured_features.size() % (size_t) feat_row == 0) {
                    const int n_rows = (int) (staged.captured_features.size() / (size_t) feat_row);
                    append_slot_features(pending.slot, staged.captured_features.data(), n_rows);
                }
            }
        }
        std::vector<float>().swap(staged.captured_features);
        // The prompt is in the paged slot: its batch-width prefill arenas
        // (above 1 GiB after a 40K-token prompt) and the pools' cached
        // temporaries would otherwise stay until this staging cache's next
        // prompt, and another slot's long prompt then runs out of memory. A
        // finished prompt is never in the pass still in flight (members count
        // their rows when their pass completes), so this runs beside one too.
        b_.release_staged_prefill_scratch(*staged.staging);
        // Copied (or failed): the staging cache is free for the next request.
        staged.staging = nullptr;
    }
}

bool DeepSeek4BatchEngine::set_block(int slot, int logical, int32_t physical) {
    if (slot < 0 || slot >= slots_.slot_count() || logical < 0 ||
        (uint32_t) logical >= stride_) return false;
    host_tables_[(size_t)slot * stride_ + (size_t)logical] = physical;
    return true;
}

void DeepSeek4BatchEngine::fail_prefill(
        int slot, std::vector<PrefillOutput> & outputs,
        const std::string & error) {
    std::fprintf(stderr, "[deepseek4-parallel] prefill slot %d: %s\n",
                 slot, error.c_str());
    PrefillOutput out;
    out.slot = slot;
    out.status = PrefillOutput::Status::failed;
    out.error = error;
    outputs.push_back(std::move(out));
}

BatchEngine::StepResult DeepSeek4BatchEngine::step(const StepPlan & plan) {
    using Clock = std::chrono::steady_clock;
    const auto phase_t0 = Clock::now();
    const char * timing_env = std::getenv("LUCE_DS4_TIMING");
    const bool timing = timing_env && *timing_env && std::strcmp(timing_env, "0") != 0;
    DeepSeek4StepTelemetry telemetry;
    StepResult result;
    const std::vector<StepInput> & inputs = plan.decode;

    auto fail_step = [&](const std::string & error) {
        result.decode.clear();
        result.prefills.clear();
        result.error = error;
        return std::move(result);
    };

    const StepPlanLimits limits = step_plan_limits((int)inputs.size());
    if (const char * err = validate_step_plan(plan, slots_, limits, b_.w_.n_vocab, step_scratch_)) {
        return fail_step(err);
    }
    if (inputs.empty() && plan.prefills.empty()) return result;

    const bool had_pending_images = !pending_images_.empty();
    if (had_pending_images) {
        bool idle = inputs.empty();
        for (const PrefillSlice & slice : plan.prefills) idle = idle && pending_image(slice.slot);
        advance_pending_images(!inputs.empty(), idle);
    }

    // Batched DSpark speculative decode when all active slots are decoding
    // and eligible for uniform-width verification.
    if (const int spec_q = spec_verify_width(plan); spec_q >= 2) {
        StepResult spec_res = batched_dspark_step(plan, spec_q);
        // Empty error with empty decode means transient KV-pool busy for q>1:
        // fall through cleanly to ordinary q=1 decode below.
        if (!spec_res.decode.empty() || !spec_res.error.empty()) {
            return spec_res;
        }
    }

    auto & lane_tokens = lane_tokens_;
    auto & lane_positions = lane_positions_;
    auto & lane_slots = lane_slots_;
    auto & decode_lanes = decode_lanes_;
    lane_tokens.clear();
    lane_positions.clear();
    lane_slots.clear();
    decode_lanes.clear();
    lane_tokens.reserve(inputs.size() + plan.prefills.size());
    lane_positions.reserve(inputs.size() + plan.prefills.size());
    lane_slots.reserve(inputs.size() + plan.prefills.size());
    decode_lanes.reserve(inputs.size());
    result.decode.reserve(inputs.size());
    result.prefills.reserve(plan.prefills.size());

    BatchSlotManager::StagedAppends staged_rollback(
        slots_, staged_decode_scratch_, staged_prefill_scratch_,
        inputs.size(), plan.prefills.size());

    for (const StepInput & input : inputs) {
        DecodeOutput out;
        out.slot = input.slot;
        BatchSlotManager::StepAppend append =
            slots_.append_token(input.slot, input.token);
        while (!append.ok && append.busy && evict_one_gpu_prefix()) {
            append = slots_.append_token(input.slot, input.token);
        }
        if (!append.ok) {
            out.failed = true;
            out.error = append.busy
                ? "paged KV pool exhausted during DeepSeek4 decode; raise "
                  "--kv-pool-tokens or lower --max-ctx/--max-concurrency"
                : "DeepSeek4 decode K/V append failed";
            decode_lanes.push_back(-1);
            result.decode.push_back(std::move(out));
            continue;
        }
        if (append.new_block >= 0 &&
            !set_block(input.slot, append.new_block_index,
                       append.new_block)) {
            slots_.rollback_step(input.slot);
            out.failed = true;
            out.error = "DeepSeek4 decode block-table update failed";
            decode_lanes.push_back(-1);
            result.decode.push_back(std::move(out));
            continue;
        }
        staged_rollback.decode(input.slot);
        decode_lanes.push_back((int)lane_tokens.size());
        lane_tokens.push_back(input.token);
        lane_positions.push_back(append.position);
        lane_slots.push_back(input.slot);
        result.decode.push_back(std::move(out));
    }

    auto & prefill_lanes = prefill_lanes_;
    prefill_lanes.clear();
    prefill_lanes.reserve(plan.prefills.size());
    for (const PrefillSlice & slice : plan.prefills) {
        if (PendingImage * pending = pending_image(slice.slot)) {
            // A staged image request reports its failure here, where its
            // slot is planned; until its prefix is copied in, it sits out.
            const DeepSeek4StagedPrefill & staged = pending->staged;
            const bool failed = !staged.error.empty();
            const bool copied = !failed && staged.done >= staged.prefix &&
                                !staged.staging && !staged.deferred_start;
            if (failed) {
                fail_prefill(slice.slot, result.prefills, staged.error);
                // Its queued encode must not keep the encoder from others.
                if (staged.images) b_.cancel_image_encode(*staged.images);
            }
            if (failed || copied) {
                pending_images_.erase(pending_images_.begin() + (pending - pending_images_.data()));
            }
            if (!copied) {
                // Still staging: report the slot as advanced, with no row run.
                if (!failed) {
                    PrefillOutput waiting;
                    waiting.slot = slice.slot;
                    result.prefills.push_back(std::move(waiting));
                }
                continue;
            }
        }
        const BatchSlot & before = slots_.slot(slice.slot);
        const int remaining = before.prompt_len - before.cur_pos;
        int n_rows = std::min(slice.max_tokens, remaining);
        if (before.pending_capture.valid() &&
            before.cur_pos < before.pending_capture.checkpoint.tokens) {
            n_rows = std::min(n_rows, before.pending_capture.checkpoint.tokens - before.cur_pos);
        }
        int first_new_block = -1;
        if (n_rows < 1 ||
            !slots_.append_prefill_into(
                slice.slot, n_rows,
                prefill_rows_scratch_, prefill_blocks_scratch_,
                first_new_block) ||
            prefill_rows_scratch_.size() != (size_t)n_rows) {
            fail_prefill(slice.slot, result.prefills,
                         "DeepSeek4 prefill K/V append failed");
            continue;
        }
        bool blocks_ok = true;
        for (size_t i = 0; i < prefill_blocks_scratch_.size(); ++i) {
            blocks_ok = set_block(slice.slot, first_new_block + (int) i,
                                  prefill_blocks_scratch_[i]) && blocks_ok;
        }
        if (!blocks_ok) {
            slots_.rollback_prefill(slice.slot, n_rows);
            fail_prefill(slice.slot, result.prefills,
                         "DeepSeek4 prefill block-table update failed");
            continue;
        }
        staged_rollback.prefill(slice.slot, n_rows);
        const BatchSlot & slot = slots_.slot(slice.slot);
        const bool commit = slot.cur_pos == slot.prompt_len;
        PrefixCaptureTicket lane_capture;
        if (slot.pending_capture.valid() &&
            slot.cur_pos == slot.pending_capture.checkpoint.tokens) {
            lane_capture = slot.pending_capture;
        }
        // One gathered lane per prompt row, in chronological order. Only the
        // chunk's last row can need logits.
        const int first = slot.cur_pos - n_rows;
        for (int pos = first; pos < slot.cur_pos; ++pos) {
            lane_tokens.push_back(slot.sample_history[(size_t) pos]);
            lane_positions.push_back(pos);
            lane_slots.push_back(slice.slot);
        }
        prefill_lanes.push_back(
            {slice.slot, (int) lane_tokens.size() - 1, commit, lane_capture});
    }

    if (lane_tokens.empty()) {
        staged_rollback.commit();
        report_captures(result.prefills);
        return result;
    }
    // fail_step drops the prefill failures staging recorded, and staged image
    // work may already have advanced/erased pending_images_: the step is clean
    // only without either.
    const bool staging_clean = !had_pending_images && std::none_of(
        result.prefills.begin(), result.prefills.end(),
        [](const PrefillOutput & out) { return out.status == PrefillOutput::Status::failed; });
    if (lane_tokens.size() > (size_t) DEEPSEEK4_MAX_GATHERED_ROWS) {
        result.state_clean = staging_clean;
        return fail_step("DeepSeek4 gathered step exceeds maximum rows");
    }

    const auto embed_t0 = Clock::now();
    step_embeddings_.resize((size_t)b_.w_.n_embd * lane_tokens.size());
    if (!b_.w_.embedder.embed(lane_tokens.data(), (int)lane_tokens.size(),
                              step_embeddings_.data())) {
        result.state_clean = staging_clean;
        return fail_step("DeepSeek4 token embedding failed");
    }

    if (timing) telemetry.embed_us += std::chrono::duration_cast<
        std::chrono::microseconds>(Clock::now() - embed_t0).count();
    compact_tables_.resize(lane_tokens.size() * stride_);
    for (size_t lane = 0; lane < lane_slots.size(); ++lane) {
        std::copy_n(
            host_tables_.data() + (size_t)lane_slots[lane] * stride_,
            stride_, compact_tables_.data() + lane * stride_);
    }

    logit_lanes_.assign(lane_tokens.size(), 0);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const int lane = decode_lanes[i];
        if (lane >= 0 &&
            slots_.slot(inputs[i].slot).sampler.needs_logit_processing()) {
            logit_lanes_[(size_t) lane] = 1;
        }
    }
    for (const PrefillLane & prefill : prefill_lanes) {
        if (prefill.commit &&
            slots_.slot(prefill.slot).sampler.needs_logit_processing()) {
            logit_lanes_[(size_t) prefill.lane] = 1;
        }
    }

    auto & logits = step_logits_;
    auto & argmax = step_argmax_;
    // Bucketed histories pad each lane's rows to a stride (masked), which
    // changes the attention reduction. V4.1 buckets every hybrid step, so a
    // sequence's arithmetic never depends on whether another one is still
    // prefilling in the same step.
    const bool bucket_history = b_.moe_hybrid_ &&
        (plan.prefills.empty() || b_.w_.hc_staggered_pre);
    Ds4PagedSpecHooks plain_spec_hooks;
    const bool capture_plain = spec_active();
    if (capture_plain) {
        plain_spec_hooks.capture_layer_ids = &b_.spec_drafter_->capture_layer_ids;
        plain_spec_hooks.capture_out = &plain_capture_out_;
    }
    const std::string residual_dump_path = deepseek4_residual_dump_path();
    int residual_dump_lane = -1;
    if (!residual_dump_path.empty()) {
        int committing = 0;
        for (const PrefillLane & prefill : prefill_lanes) {
            if (prefill.commit) {
                residual_dump_lane = prefill.lane;
                ++committing;
            }
        }
        if (committing > 1) {
            std::fprintf(stderr,
                         "[deepseek4] LUCE_DUMP_RESIDUALS: %d prompts commit in one step; "
                         "only lane %d is dumped (run without --paged-attention for a full set)\n",
                         committing, residual_dump_lane);
        }
    }
    DeepSeek4ResidualDump residual_dump;
    DeepSeek4ResidualDump * residual_dump_ptr =
        (residual_dump_lane >= 0) ? &residual_dump : nullptr;

    staged_rollback.commit();
    if (!deepseek4_paged_gathered_step(
            b_.backend_, b_.cfg_.device.gpu, b_.w_, b_.paged_cache_,
            step_embeddings_.data(), lane_tokens.data(), lane_positions.data(),
            lane_slots.data(), (uint32_t)lane_tokens.size(),
            compact_tables_.data(), stride_, bucket_history,
            logit_lanes_.data(), logits, argmax,
            b_.moe_hybrid_.get(), b_.routing_stats_.get(),
            timing ? &telemetry : nullptr,
            capture_plain ? &plain_spec_hooks : nullptr,
            residual_dump_ptr, residual_dump_lane)) {
        return fail_step("DeepSeek4 gathered paged graph failed");
    }
    if (capture_plain && !plain_capture_out_.empty()) {
        const size_t feat_row = (size_t) b_.spec_drafter_->n_target_layers * (size_t) b_.w_.n_embd;
        if (feat_row > 0 && plain_capture_out_.size() == feat_row * lane_tokens.size()) {
            size_t lane = 0;
            while (lane < lane_slots.size()) {
                const int sid = lane_slots[lane];
                if (sid < 0) { ++lane; continue; }
                size_t run = 1;
                while (lane + run < lane_slots.size() && lane_slots[lane + run] == sid) ++run;
                append_slot_features(sid, plain_capture_out_.data() + lane * feat_row, (int) run);
                lane += run;
            }
        }
    }
    if (residual_dump_ptr) {
        std::string dump_err;
        if (!residual_dump.write_to_file(residual_dump_path, &dump_err)) {
            std::fprintf(stderr, "[deepseek4] residual dump failed: %s\n",
                         dump_err.c_str());
        }
    }

    const auto sample_t0 = Clock::now();
    auto sample_lane = [&](int slot_id, int lane) {
        BatchSlot & slot = slots_.slot(slot_id);
        if (!slot.sampler.needs_logit_processing()) {
            return argmax[(size_t)lane];
        }
        return sample_logits(
            logits.data() + (size_t)lane * b_.w_.n_vocab,
            b_.w_.n_vocab, slot.sampler, slot.sample_history, slot.rng);
    };

    for (size_t i = 0; i < inputs.size(); ++i) {
        const int lane = decode_lanes[i];
        if (lane < 0) continue;
        DecodeOutput & out = result.decode[i];
        slots_.commit_step(out.slot);
        out.token = sample_lane(out.slot, lane);
    }
    for (const PrefillLane & prefill : prefill_lanes) {
        PrefillOutput out;
        out.slot = prefill.slot;
        if (prefill.capture.valid()) {
            slots_.slot(prefill.slot).pending_capture = {};
            out.prefix_store = capture_slot_prefix(prefill.slot, prefill.capture);
        }
        if (prefill.commit) {
            out.status = PrefillOutput::Status::completed;
            out.token = sample_lane(prefill.slot, prefill.lane);
            slots_.commit_prefill(prefill.slot);
        }
        result.prefills.push_back(std::move(out));
    }
    if (timing) {
        telemetry.sample_us += std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - sample_t0).count();
        const char * phase = plan.prefills.empty() ? "paged-decode"
            : inputs.empty() ? "paged-prefill" : "paged-mixed";
        log_deepseek4_step_telemetry(phase, (int)lane_tokens.size(), 1,
            std::chrono::duration<double>(Clock::now() - phase_t0).count(), telemetry);
    }
    report_captures(result.prefills);
    return result;
}

bool DeepSeek4BatchEngine::reserve_decode(const StepPlan & plan) {
    const StepPlanLimits limits = step_plan_limits((int)plan.decode.size());
    int spec_growth = 1;
    if (spec_active() && plan.prefills.empty() && !plan.decode.empty()) {
        const int max_q = spec_verify_width(plan);
        if (max_q >= 2) spec_growth = max_q;
    }
    if (!build_decode_reserve_growth(
            plan, slots_, limits, b_.w_.n_vocab, step_scratch_,
            [&](size_t, const StepInput & input) {
                if (spec_growth <= 1 || !input.allow_speculation) return 1;
                const int room = std::max(1, max_context() - slots_.slot(input.slot).cur_pos);
                return std::min(spec_growth, room);
            })) {
        return false;
    }
    bool ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    while (!ok && evict_one_gpu_prefix()) {
        ok = slots_.reserve_decode(step_scratch_.reserve_growth);
    }
    if (ok) return true;
    if (spec_growth > 1) {
        if (!build_decode_reserve_growth(
                plan, slots_, limits, b_.w_.n_vocab, step_scratch_,
                [](size_t, const StepInput &) { return 1; })) {
            return false;
        }
        ok = slots_.reserve_decode(step_scratch_.reserve_growth);
        while (!ok && evict_one_gpu_prefix()) {
            ok = slots_.reserve_decode(step_scratch_.reserve_growth);
        }
        return ok;
    }
    return false;
}

bool DeepSeek4BatchEngine::spec_active() const {
    return b_.spec_enabled_ && b_.spec_drafter_ != nullptr &&
           b_.w_.hc_staggered_pre &&
           (!b_.moe_hybrid_ || !b_.moe_hybrid_->streams_cold_experts()) &&
           !(b_.w_.lora && b_.w_.lora->has(b_.w_.output));
}

void DeepSeek4BatchEngine::reset_slot_spec(int slot) {
    if (slot >= 0 && (size_t) slot < slot_spec_.size()) {
        slot_spec_[(size_t) slot].reset();
    }
    deepseek4_dspark_reset_batched_slot(slot);
}

void DeepSeek4BatchEngine::append_slot_features(int slot, const float * src, int n_rows) {
    if (!spec_active() || !src || n_rows <= 0 ||
        slot < 0 || (size_t) slot >= slot_spec_.size()) {
        return;
    }
    const int n_swa = b_.w_.n_swa;
    const size_t feat_row = (size_t) b_.spec_drafter_->n_target_layers * (size_t) b_.w_.n_embd;
    if (n_swa <= 0 || feat_row == 0) return;
    const int cap_rows = 2 * n_swa;
    SlotSpecState & st = slot_spec_[(size_t) slot];
    if (st.feat_win.size() != (size_t) cap_rows * feat_row) {
        st.feat_win.resize((size_t) cap_rows * feat_row, 0.0f);
        st.feat_start = 0;
        st.feat_len = 0;
    }
    if (n_rows >= n_swa) {
        std::memcpy(st.feat_win.data(),
                    src + (size_t) (n_rows - n_swa) * feat_row,
                    sizeof(float) * (size_t) n_swa * feat_row);
        st.feat_start = 0;
        st.feat_len = n_swa;
        return;
    }
    // Slide within the 2*n_swa buffer in O(1); compact to offset 0 only once
    // every ~n_swa appended rows instead of memmoving ~7.5 MiB/slot every step.
    if (st.feat_start + st.feat_len + n_rows > cap_rows) {
        const int keep = std::min(st.feat_len, n_swa - n_rows);
        if (keep > 0) {
            std::memmove(st.feat_win.data(),
                         st.feat_win.data() + (size_t) (st.feat_start + st.feat_len - keep) * feat_row,
                         sizeof(float) * (size_t) keep * feat_row);
        }
        st.feat_start = 0;
        st.feat_len = keep;
    }
    std::memcpy(st.feat_win.data() + (size_t) (st.feat_start + st.feat_len) * feat_row,
                src, sizeof(float) * (size_t) n_rows * feat_row);
    const int total = st.feat_len + n_rows;
    if (total > n_swa) {
        st.feat_start += total - n_swa;
        st.feat_len = n_swa;
    } else {
        st.feat_len = total;
    }
}

int DeepSeek4BatchEngine::spec_verify_width(const StepPlan & plan) const {
    if (!spec_active() || !plan.prefills.empty() || plan.decode.empty()) return 0;
    const int n = (int) plan.decode.size();
    const DSparkDrafter & d = *b_.spec_drafter_;
    int q_cap = std::min({d.block_size + 1, kMaxSpecRollbackTokens,
                          DEEPSEEK4_MAX_GATHERED_ROWS / n});
    if (const char * qs = std::getenv("LUCE_DS4_SPEC_Q")) {
        const int v = std::atoi(qs);
        if (v >= 1) q_cap = std::min(q_cap, v);
    }
    if (q_cap < 2) return 0;
    for (const StepInput & input : plan.decode) {
        if (!input.allow_speculation) return 0;
        const int sid = input.slot;
        if (sid < 0 || (size_t) sid >= slot_spec_.size()) return 0;
        if (slot_spec_[(size_t) sid].feat_len <= 0) return 0;
        const BatchSlot & slot = slots_.slot(sid);
        const int room = max_context() - slot.cur_pos;
        if (room < 2) return 0;
        q_cap = std::min(q_cap, room);
    }
    return q_cap >= 2 ? q_cap : 0;
}

bool DeepSeek4BatchEngine::ensure_raw_rollback_buffer() {
    if (raw_rb_buf_) return true;
    if (!b_.backend_ || b_.paged_cache_.layers.empty()) return false;
    const ggml_tensor * raw0 = b_.paged_cache_.layers[0].raw_kv;
    if (!raw0) return false;
    raw_rb_row_bytes_ = ggml_row_size(raw0->type, raw0->ne[0]);
    raw_rb_slot_stride_ = (size_t) kMaxSpecRollbackTokens * raw_rb_row_bytes_;
    raw_rb_layer_stride_ = (size_t) slots_.slot_count() * raw_rb_slot_stride_;
    const size_t total = (size_t) b_.w_.n_layer * raw_rb_layer_stride_;
    if (total == 0) return false;
    raw_rb_buf_ = ggml_backend_alloc_buffer(b_.backend_, total);
    if (!raw_rb_buf_) return false;
    raw_rb_base_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(raw_rb_buf_));
    if (!raw_rb_base_) {
        ggml_backend_buffer_free(raw_rb_buf_);
        raw_rb_buf_ = nullptr;
        return false;
    }
    return true;
}

BatchEngine::StepResult DeepSeek4BatchEngine::batched_dspark_step(
        const StepPlan & plan, int q) {
    using Clock = std::chrono::steady_clock;
    const auto step_t0 = Clock::now();
    const char * timing_env = std::getenv("LUCE_DS4_TIMING");
    const bool timing = timing_env && *timing_env && std::strcmp(timing_env, "0") != 0;
    DeepSeek4StepTelemetry telemetry;
    StepResult result;
    const std::vector<StepInput> & inputs = plan.decode;
    const int n = (int) inputs.size();
    const DSparkDrafter & drafter = *b_.spec_drafter_;
    const int block = drafter.block_size;
    const int n_embd = b_.w_.n_embd;
    const int n_cand = q - 1;
    const size_t feat_row = (size_t) drafter.n_target_layers * (size_t) n_embd;
    ggml_backend_t drafter_backend = drafter.core.backend ? drafter.core.backend : b_.backend_;
    const bool zero_copy_draft =
        drafter_backend == b_.backend_ && ggml_backend_is_cuda(b_.backend_);

    if (!ensure_raw_rollback_buffer()) return result;  // fallback to q=1

    auto clear_trailing_blocks = [&](int slot_id, int commit_pos) {
        const uint32_t first_drop = commit_pos > 0
            ? (uint32_t) ((commit_pos - 1) / DS4_PAGE_TOKENS) + 1u
            : 0u;
        int32_t * table = host_tables_.data() + (size_t) slot_id * stride_;
        for (uint32_t b = first_drop; b < stride_; ++b) {
            if (table[b] < 0) break;
            table[b] = -1;
        }
    };

    auto append_raw_kv_ring_copies = [&](std::vector<ggml_cuda_copy_desc> & copies,
                                         int sid, int vpos, int k_begin, bool to_rollback) {
        for (int il = 0; il < b_.w_.n_layer; ++il) {
            ggml_tensor * raw_kv = b_.paged_cache_.layers[(size_t) il].raw_kv;
            if (!raw_kv || !raw_kv->data) continue;
            uint8_t * raw_base = (uint8_t *) raw_kv->data;
            int k = k_begin;
            while (k < q) {
                if (vpos + k < (int) DS4_PAGE_TOKENS) { ++k; continue; }
                const int ring_start = (vpos + k) % DS4_PAGE_TOKENS;
                int run = 1;
                while (k + run < q && ring_start + run < (int) DS4_PAGE_TOKENS) ++run;
                const size_t raw_off = (size_t) sid * raw_kv->nb[2] +
                                       (size_t) ring_start * raw_kv->nb[1];
                const size_t rb_off = (size_t) il * raw_rb_layer_stride_ +
                                      (size_t) sid * raw_rb_slot_stride_ +
                                      (size_t) k * raw_rb_row_bytes_;
                const size_t bytes = (size_t) run * raw_rb_row_bytes_;
                if (to_rollback) {
                    copies.push_back({raw_base + raw_off, raw_rb_base_ + rb_off, bytes});
                } else {
                    copies.push_back({raw_rb_base_ + rb_off, raw_base + raw_off, bytes});
                }
                k += run;
            }
        }
    };

    // Canonical ascending slot-ID order collapses N! slot permutations in the
    // cached graph shape key down to 1 while returning result.decode in the
    // caller's exact plan.decode order.
    std::vector<int> slot_order((size_t) n);
    for (int i = 0; i < n; ++i) slot_order[(size_t) i] = i;
    std::sort(slot_order.begin(), slot_order.end(), [&](int a, int b) {
        return inputs[(size_t) a].slot < inputs[(size_t) b].slot;
    });

    // ── 1. Batched DSpark drafter forward across all n slots ──
    const auto t_draft0 = Clock::now();
    spec_slot_ids_.resize((size_t) n);
    spec_seeds_.resize((size_t) n);
    spec_committed_.resize((size_t) n);
    spec_ctx_lens_.resize((size_t) n);
    spec_ctx_ptrs_.resize((size_t) n);
    spec_noise_ids_.resize((size_t) n * (size_t) block);
    for (int s = 0; s < n; ++s) {
        const StepInput & inp = inputs[(size_t) slot_order[(size_t) s]];
        const int sid = inp.slot;
        const BatchSlot & bslot = slots_.slot(sid);
        const SlotSpecState & st = slot_spec_[(size_t) sid];
        spec_slot_ids_[(size_t) s] = sid;
        spec_seeds_[(size_t) s] = inp.token;
        spec_committed_[(size_t) s] = bslot.cur_pos;
        spec_ctx_lens_[(size_t) s] = st.feat_len;
        spec_ctx_ptrs_[(size_t) s] = st.feat_data(feat_row);
        spec_noise_ids_[(size_t) s * (size_t) block] = inp.token;
        for (int b = 1; b < block; ++b) {
            spec_noise_ids_[(size_t) s * (size_t) block + (size_t) b] = drafter.mask_token_id;
        }
    }
    spec_noise_embed_.resize((size_t) n * (size_t) block * (size_t) n_embd);
    if (!b_.w_.embedder.embed(spec_noise_ids_.data(), n * block, spec_noise_embed_.data())) {
        result.error = "DeepSeek4 batched DSpark noise embedding failed";
        return result;
    }
    DsparkBatchedDeviceOut draft_dev{};
    if (!deepseek4_dspark_draft_forward_batched(
            drafter_backend, drafter, n, spec_slot_ids_.data(),
            spec_noise_embed_.data(), spec_ctx_ptrs_.data(),
            spec_ctx_lens_.data(), spec_committed_.data(),
            spec_draft_hidden_, nullptr,
            zero_copy_draft ? &draft_dev : nullptr)) {
        return result;  // clean fallback to q=1
    }
    const auto t_draft1 = Clock::now();

    // ── 2. Batched Markov head across all n slots (zero-copy D2D when co-located) ──
    if (!zero_copy_draft) {
        spec_cand_hidden_.resize((size_t) n_cand * (size_t) n * (size_t) n_embd);
        for (int d = 0; d < n_cand; ++d) {
            for (int s = 0; s < n; ++s) {
                const float * src = spec_draft_hidden_.data() +
                                    (size_t) (s * block + d) * (size_t) n_embd;
                float * dst = spec_cand_hidden_.data() +
                              (size_t) (d * n + s) * (size_t) n_embd;
                std::memcpy(dst, src, sizeof(float) * (size_t) n_embd);
            }
        }
    }
    DraftWeights dw{};
    dw.n_embd = drafter.core.n_embd;
    dw.dspark.enabled = drafter.dspark_enabled;
    dw.dspark.markov_rank = drafter.markov_rank;
    dw.dspark.vocab_size = drafter.vocab_size;
    dw.dspark.confidence_dim = drafter.confidence_dim;
    dw.dspark.markov_w1 = drafter.markov_w1;
    dw.dspark.markov_w2 = drafter.markov_w2;
    dw.dspark.confidence_w = drafter.confidence_w;
    dw.dspark.confidence_b = drafter.confidence_b;
    bool head_ok = false;
    {
        const bool prev_inv = ggml_backend_cuda_set_mmvq_batch_invariant(n * n_cand <= 8);
        head_ok = dspark_markov_correct_greedy_chain_fused_batched(
            dw, b_.backend_, b_.w_.output,
            zero_copy_draft ? nullptr : spec_cand_hidden_.data(),
            n, q, spec_seeds_.data(), spec_draft_tokens_,
            nullptr, nullptr,
            zero_copy_draft ? draft_dev.hidden : nullptr,
            nullptr,
            zero_copy_draft ? draft_dev.block_size : 0);
        ggml_backend_cuda_set_mmvq_batch_invariant(prev_inv);
    }
    if (!head_ok || (int) spec_draft_tokens_.size() != n * q) {
        return result;  // clean fallback to q=1
    }
    for (int32_t & tok : spec_draft_tokens_) {
        if (tok < 0 || tok >= b_.w_.n_vocab) tok = 0;
    }
    const auto t_head1 = Clock::now();

    // ── 3. Stage q KV rows per slot & save wrapped raw_kv rows on-device ──
    BatchSlotManager::StagedAppends staged_rollback(
        slots_, staged_decode_scratch_, staged_prefill_scratch_,
        (size_t) n, 0);
    spec_appends_.resize((size_t) n);
    spec_verify_pos_.resize((size_t) n);
    spec_lane_base_.resize((size_t) n);
    lane_tokens_.clear();
    lane_positions_.clear();
    lane_slots_.clear();
    lane_tokens_.reserve((size_t) n * (size_t) q);
    lane_positions_.reserve((size_t) n * (size_t) q);
    lane_slots_.reserve((size_t) n * (size_t) q);

    bool stage_ok = true;
    int staged_count = 0;
    for (int s = 0; s < n; ++s) {
        const int sid = spec_slot_ids_[(size_t) s];
        const int32_t * dtok = spec_draft_tokens_.data() + (size_t) s * (size_t) q;
        auto & app = spec_appends_[(size_t) s];
        if (!slots_.append_tokens_into(sid, dtok, q, app) || !app.ok) {
            stage_ok = false;
            break;
        }
        bool blocks_ok = true;
        for (size_t bi = 0; bi < app.new_blocks.size(); ++bi) {
            blocks_ok = set_block(sid, app.first_new_block + (int) bi, app.new_blocks[bi]) && blocks_ok;
        }
        if (!blocks_ok) {
            slots_.rollback_step(sid);
            clear_trailing_blocks(sid, app.position);
            stage_ok = false;
            break;
        }
        staged_rollback.decode(sid);
        spec_verify_pos_[(size_t) s] = app.position;
        ++staged_count;
        spec_lane_base_[(size_t) s] = (int) lane_tokens_.size();
        for (int k = 0; k < q; ++k) {
            lane_tokens_.push_back(dtok[k]);
            lane_positions_.push_back((int64_t) app.position + k);
            lane_slots_.push_back(sid);
        }
    }
    if (!stage_ok) {
        // StagedAppends rolls back slots_; restore host_tables_ trailing blocks too.
        for (int s = 0; s < staged_count; ++s) {
            clear_trailing_blocks(spec_slot_ids_[(size_t) s], spec_verify_pos_[(size_t) s]);
        }
        return result;  // fallback cleanly to q=1
    }

    // Snapshot wrapped raw_kv rows before verify in ONE batched D2D copy.
    // Row k=0 is always committed (accept >= 1), so only k=1..q-1 can be rolled
    // back; coalesce contiguous ring spans to minimize copy descriptors.
    {
        std::vector<ggml_cuda_copy_desc> save_copies;
        save_copies.reserve((size_t) b_.w_.n_layer * (size_t) n * 2u);
        for (int s = 0; s < n; ++s) {
            append_raw_kv_ring_copies(save_copies, spec_slot_ids_[(size_t) s],
                                      spec_verify_pos_[(size_t) s], /*k_begin=*/1,
                                      /*to_rollback=*/true);
        }
        if (!save_copies.empty()) {
            ggml_backend_cuda_copy_batch_async(b_.backend_, save_copies.data(), (int) save_copies.size());
        }
    }

    // ── 4. ONE batched target verify over all n * q lanes ──
    const uint32_t total_lanes = (uint32_t) lane_tokens_.size();
    step_embeddings_.resize((size_t) n_embd * total_lanes);
    if (!b_.w_.embedder.embed(lane_tokens_.data(), (int) total_lanes, step_embeddings_.data())) {
        for (int s = 0; s < n; ++s) {
            clear_trailing_blocks(spec_slot_ids_[(size_t) s], spec_verify_pos_[(size_t) s]);
        }
        result.error = "DeepSeek4 batched verify embedding failed";
        result.state_clean = true;
        return result;
    }
    compact_tables_.resize((size_t) total_lanes * stride_);
    for (uint32_t lane = 0; lane < total_lanes; ++lane) {
        std::copy_n(host_tables_.data() + (size_t) lane_slots_[lane] * stride_,
                    stride_, compact_tables_.data() + (size_t) lane * stride_);
    }
    logit_lanes_.assign(total_lanes, 0);
    for (int s = 0; s < n; ++s) {
        const int sid = spec_slot_ids_[(size_t) s];
        if (slots_.slot(sid).sampler.needs_logit_processing()) {
            const int base = spec_lane_base_[(size_t) s];
            for (int k = 0; k < q; ++k) logit_lanes_[(size_t) (base + k)] = 1;
        }
    }

    const auto t_verify0 = Clock::now();
    Ds4PagedSpecHooks hooks;
    hooks.capture_layer_ids = &drafter.capture_layer_ids;
    hooks.capture_out = &spec_capture_out_;
    hooks.window_rows = &spec_window_rows_;
    const bool bucket_history = b_.moe_hybrid_ != nullptr;
    if (!deepseek4_paged_gathered_step(
            b_.backend_, b_.cfg_.device.gpu, b_.w_, b_.paged_cache_,
            step_embeddings_.data(), lane_tokens_.data(), lane_positions_.data(),
            lane_slots_.data(), total_lanes, compact_tables_.data(), stride_,
            bucket_history, logit_lanes_.data(), step_logits_, step_argmax_,
            b_.moe_hybrid_.get(), b_.routing_stats_.get(),
            timing ? &telemetry : nullptr, &hooks)) {
        for (int s = 0; s < n; ++s) {
            clear_trailing_blocks(spec_slot_ids_[(size_t) s], spec_verify_pos_[(size_t) s]);
        }
        result.error = "DeepSeek4 batched DSpark verify graph failed";
        result.state_clean = false;
        return result;
    }
    const auto t_verify1 = Clock::now();

    // ── 5. Verify per slot, commit accepted prefix, batch-restore rejected state ──
    std::vector<ggml_cuda_copy_desc> rb_copies;
    rb_copies.reserve((size_t) b_.w_.n_layer * (size_t) n * (size_t) q + (size_t) n * 8);
    result.decode.resize((size_t) n);
    const bool have_cap = feat_row > 0 && spec_capture_out_.size() == feat_row * (size_t) total_lanes;
    int total_emitted = 0;
    int total_matched = 0;

    for (int s = 0; s < n; ++s) {
        const int sid = spec_slot_ids_[(size_t) s];
        const int vpos = spec_verify_pos_[(size_t) s];
        const int lane_base = spec_lane_base_[(size_t) s];
        const int32_t * dtok = spec_draft_tokens_.data() + (size_t) s * (size_t) q;
        BatchSlot & bslot = slots_.slot(sid);

        int accept = 1;
        int32_t bonus = -1;
        if (!bslot.sampler.needs_logit_processing()) {
            for (int k = 0; k < q - 1; ++k) {
                if (dtok[k + 1] == step_argmax_[(size_t) (lane_base + k)]) {
                    ++accept;
                } else {
                    break;
                }
            }
            bonus = step_argmax_[(size_t) (lane_base + accept - 1)];
        } else {
            if ((int) spec_dist_rows_.size() < q) spec_dist_rows_.resize((size_t) q);
            const std::vector<int32_t> base_pen = bslot.penalty_history();
            for (int k = 0; k < q; ++k) {
                dspark_row_history(bslot.sampler, base_pen, dtok, k, spec_row_hist_);
                sampler_distribution(
                    step_logits_.data() + (size_t) (lane_base + k) * (size_t) b_.w_.n_vocab,
                    b_.w_.n_vocab, bslot.sampler, spec_row_hist_,
                    spec_dist_rows_[(size_t) k]);
            }
            const DSparkSampleStep sample =
                dspark_spec_sample_accept(spec_dist_rows_, dtok, q, bslot.rng);
            accept = sample.accept;
            bonus = sample.bonus;
        }
        // Stop immediately at EOS so no post-EOS token is emitted or committed.
        for (int i = 1; i <= accept; ++i) {
            const int32_t tok = (i < accept) ? dtok[i] : bonus;
            if (token_is_eos(tok)) {
                accept = i;
                bonus = tok;
                break;
            }
        }

        const int commit_pos = vpos + accept;
        if (!slots_.commit_step_prefix(sid, accept)) {
            result.decode.clear();
            result.error = "DeepSeek4 batched DSpark prefix commit failed";
            return result;
        }
        clear_trailing_blocks(sid, commit_pos);

        if (accept < q) {
            append_raw_kv_ring_copies(rb_copies, sid, vpos, /*k_begin=*/accept,
                                      /*to_rollback=*/false);
            // Restore V4.1 ratio-2 compressor window row 0 when commit_pos is odd.
            for (int il = 0; il < b_.w_.n_layer; ++il) {
                const int ratio = (int) b_.w_.compress_ratios[(size_t) il];
                DeepSeek4PagedLayerCache & plc = b_.paged_cache_.layers[(size_t) il];
                if (!deepseek4_is_kv_source(b_.w_, il) ||
                    !deepseek4_is_window_state(plc.attn_compressor, ratio)) {
                    continue;
                }
                if ((size_t) il >= spec_window_rows_.kv_dev.size() ||
                    (size_t) il >= spec_window_rows_.score_dev.size()) {
                    continue;
                }
                const size_t st_row_bytes = plc.attn_compressor.state_kv->nb[1];
                const int window_start = (commit_pos / ratio) * ratio;
                for (int p = std::max(window_start, vpos); p < commit_pos; ++p) {
                    const size_t lane_idx = (size_t) (lane_base + (p - vpos));
                    if (lane_idx >= spec_window_rows_.kv_dev[(size_t) il].size() ||
                        lane_idx >= spec_window_rows_.score_dev[(size_t) il].size()) {
                        continue;
                    }
                    const ggml_tensor * kv = spec_window_rows_.kv_dev[(size_t) il][lane_idx];
                    const ggml_tensor * sc = spec_window_rows_.score_dev[(size_t) il][lane_idx];
                    if (!kv || !sc || !kv->data || !sc->data) continue;
                    const size_t dst_off = (size_t) sid * plc.attn_compressor.state_kv->nb[2] +
                                           (size_t) (p % ratio) * st_row_bytes;
                    rb_copies.push_back({kv->data, (uint8_t *) plc.attn_compressor.state_kv->data + dst_off, st_row_bytes});
                    rb_copies.push_back({sc->data, (uint8_t *) plc.attn_compressor.state_score->data + dst_off, st_row_bytes});
                }
            }
        }

        if (have_cap) {
            append_slot_features(sid, spec_capture_out_.data() + (size_t) lane_base * feat_row, accept);
        }

        DecodeOutput out;
        out.slot = sid;
        out.committed_tokens.assign(dtok + 1, dtok + accept);
        out.token = bonus;
        out.spec_offered = q - 1;
        out.spec_accepted = accept - 1;
        result.decode[(size_t) slot_order[(size_t) s]] = std::move(out);
        total_emitted += accept;
        total_matched += (accept - 1);
    }
    staged_rollback.commit();

    if (!rb_copies.empty()) {
        ggml_backend_cuda_copy_batch_async(b_.backend_, rb_copies.data(), (int) rb_copies.size());
    }
    const auto t_end = Clock::now();
    if (timing) {
        const double draft_ms = std::chrono::duration<double, std::milli>(t_draft1 - t_draft0).count();
        const double head_ms = std::chrono::duration<double, std::milli>(t_head1 - t_draft1).count();
        const double verify_ms = std::chrono::duration<double, std::milli>(t_verify1 - t_verify0).count();
        const double rb_ms = std::chrono::duration<double, std::milli>(t_end - t_verify1).count();
        const double step_ms = std::chrono::duration<double, std::milli>(t_end - step_t0).count();
        const double agg_tps = step_ms > 0.0 ? (1000.0 * (double) total_emitted / step_ms) : 0.0;
        std::fprintf(stderr,
            "[ds4-paged-spec] slots=%d q=%d emitted=%d acc=%d/%d (%.0f%%) | "
            "draft=%.1f head=%.1f verify=%.1f (build=%.1f set=%.1f comp=%.1f read=%.1f engram=%.1f) rb=%.1f step=%.1fms agg=%.1f tok/s\n",
            n, q, total_emitted, total_matched, n * (q - 1),
            100.0 * (double) total_matched / std::max(1, n * (q - 1)),
            draft_ms, head_ms, verify_ms,
            telemetry.full_graph_build_us / 1000.0, telemetry.full_graph_set_us / 1000.0,
            telemetry.full_graph_compute_us / 1000.0, telemetry.full_graph_read_us / 1000.0,
            telemetry.engram_read_us / 1000.0,
            rb_ms, step_ms, agg_tps);
    }
    return result;
}

bool DeepSeek4BatchEngine::restore_kv(int slot, std::string & error) {
    if (slots_.is_active(slot) && slots_.slot(slot).recomputing()) {
        // Parked without a checkpoint: resume as an ordinary chunked prefill
        // over the folded history, which rebuilds paged KV and slot-local
        // state together — so it must be reset exactly as at admission.
        bool ok = slots_.resume_recompute(slot);
        while (!ok && evict_one_gpu_prefix()) {
            ok = slots_.resume_recompute(slot);
        }
        if (!ok) return false;
        reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)slot);
        reset_slot_spec(slot);
        std::fill_n(host_tables_.data() + (size_t)slot * stride_, stride_, -1);
        return true;
    }
    std::vector<int32_t> blocks;
    bool ok = offload_.restore(slot, blocks, error);
    // Only evict cached prefix pins when restore failed for pool capacity
    // (offload_.restore leaves `error` empty on BlocksExhausted).
    while (!ok && error.empty() && evict_one_gpu_prefix()) {
        ok = offload_.restore(slot, blocks, error);
    }
    if (!ok) return false;
    if (blocks.size() > stride_) {
        error = "restored DeepSeek4 KV block table exceeds device capacity";
        return false;
    }
    auto * table = host_tables_.data() + static_cast<size_t>(slot) * stride_;
    std::fill_n(table, stride_, -1);
    std::copy(blocks.begin(), blocks.end(), table);
    reset_slot_spec(slot);
    return true;
}

bool DeepSeek4BatchEngine::kv_recomputable(int slot) const {
    return slot >= 0 && size_t(slot) < slot_has_images_.size() && !slot_has_images_[size_t(slot)];
}

bool DeepSeek4BatchEngine::offload_kv(int slot, size_t bytes, std::string & error) {
    // A slot still staging its image prefix has no paged KV to save yet.
    for (const auto & pending : pending_images_) {
        if (pending.slot == slot) {
            error = "image request is still prefilling";
            return false;
        }
    }
    return offload_.suspend(slot, bytes, error);
}

bool DeepSeek4BatchEngine::evict_kv(int slot, int32_t pending_token,
                                  std::string & error) {
    if (!kv_recomputable(slot)) {
        // Recompute replays token ids; image rows would come back as text.
        error = "image request KV cannot be rebuilt from its tokens";
        return false;
    }
    if (slot < 0 || slot >= slots_.slot_count() ||
        !slots_.evict_for_recompute(slot, pending_token)) {
        error = "slot history cannot be re-prefilled within the paged KV pool";
        return false;
    }
    reset_restored_kv_slot(slot);
    if (slot >= 0 && slot < slots_.slot_count()) {
        slots_.slot(slot).pending_capture = {};
    }
    offload_.discard(slot);
    return true;
}

void DeepSeek4BatchEngine::retire(int slot) {
    for (auto & pending : pending_images_) {
        if (pending.slot != slot) continue;
        // Stop its encode before its payload may go away.
        if (const auto * images = pending.staged.images.get()) b_.cancel_image_encode(*images);
        if (pending.staged.staging && b_.shared_text_staging() && !staging_in_flight(slot)) {
            b_.release_staged_prefill_scratch(*pending.staged.staging);
        }
    }
    pending_images_.erase(std::remove_if(pending_images_.begin(), pending_images_.end(),
                                         [slot](const PendingImage & p) { return p.slot == slot; }),
                          pending_images_.end());
    if (slot >= 0 && size_t(slot) < slot_has_images_.size()) {
        slot_has_images_[size_t(slot)] = 0;
        // A capture not yet reported: the scheduler cancels its transaction
        // with the slot, so nothing will commit the payload it saved.
        PrefixStoreEvent & event = capture_events_[size_t(slot)];
        if (event.status == PrefixStoreEvent::Status::saved) {
            const int cp_idx = checkpoint_index(event.ticket.checkpoint);
            discard_prefix_store(event.ticket.checkpoint);
            if (cp_idx >= 0) b_.snapshot_drop_displaced(cp_idx);
        }
        event = {};
    }
    reset_restored_kv_slot(slot);
    if (slot >= 0 && slot < slots_.slot_count()) {
        slots_.slot(slot).pending_capture = {};
    }
    offload_.discard(slot);
    reset_slot_spec(slot);
    if (!slots_.is_active(slot)) return;
    const bool long_context = slots_.slot(slot).cur_pos >= kLongStagedPromptTokens;
    slots_.retire(slot);
    reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)slot);
    std::fill_n(host_tables_.data() + (size_t)slot * stride_, stride_, -1);
    // Its long-history decode graphs serve no other slot.
    if (long_context) b_.release_paged_decode_graphs();
}

} // namespace luce::common
