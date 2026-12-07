# Unified Continuous Batching Shared Layer — Consolidation & Architecture Handoff

**Canonical base:** `origin/main` (`5e84c5d3`)
**Target branch stack:**
1. `feat/ucb-1-scheduler-http-edge` (Layer 1 / M1 — based on `origin/main`)
2. `feat/ucb-2-batching-templates-engines` (Layer 2 / M2 — stacked on Layer 1)
3. `feat/ucb-3-tests-dst` / `feat/unified-continuous-batching` (Layer 3 / M3 — stacked on Layer 2)

> **Scope note:** This consolidation unifies **only** the shared continuous batching layer and wires non-`qwen4` backends that participate in it (`Qwen35BatchEngine`, `DeepSeek4BatchEngine`) without changing any `qwen4`-specific code or per-model concurrency tuning constants.

---

## 1. Non-Negotiable Constraints

1. **R1 — Organize concurrency PRs & branches:** Inventory every concurrency PR and branch in `/home/berto/lucebox` (local, remote, and GitHub PRs) and consolidate the shared continuous batching layer into a clean, conflict-free 3-layer branch structure with a complete mapping of where every PR/branch lands.
2. **R2 — Strict `qwen4` & per-model tuning isolation:**
   - **Zero diff vs. `origin/main` on all `qwen4` / `qwen4exp`-specific files** (actively developed in `.worktrees/qwen4-35b-a3b` / PR `#1137`).
   - **Zero per-model concurrency tuning changes** (no changes to per-model prefill slice sizes, concurrency ceilings, KV quant defaults, speculative draft widths, or `share/model_cards/*.json`).
3. **R3 — Low-hanging-fruit optimizations & follow-up notes:**
   - Implement clear, zero-allocation / scratch-hoisting low-hanging-fruit optimizations in the shared layer, verified by unit tests and before/after measurements.
   - Document larger architectural, model-tuning, and kernel optimization opportunities as follow-up notes only (§6.2).
4. **CI / Contract Hygiene:**
   - Conventional commit messages on every commit (`type(scope): summary`, lowercase scope, no trailing period, blank line before body; checked by `.github/ci/check_commit_messages.py`).
   - No new undocumented `LUCE_*` / `GGML_*` environment flags.
   - Backward-compatible `BatchEngine`, `SlotKv`, `BatchSlotManager`, `PagedKvPool`, `ModelBackend`, and HTTP wire contracts.

---

## 2. Concurrency PR & Branch Inventory and Mapping

### 2.1 Complete PR / Branch Classification Table

| PR / Branch | Head Ref / Commit | State | Summary & Key Changes | Conflicts / Overlaps | Mapping in Unified Structure |
|---|---|---|---|---|---|
| **#1034** (`feat/engine-busy-queue-limit`) | `origin/feat/engine-busy-queue-limit` (`b608e7ae`; stale local `HEAD` `7908e93a`) | **MERGED** (`07a57972` on `origin/main`) | Publishes engine load (`EngineLoad`) in `/props` and enforces `--queue-limit`. | Already on `origin/main`. | **Base (`origin/main`)** — already landed; do not re-port. |
| **#1079** (`perf/continuous-batching`) | `origin/perf/continuous-batching` (`d26c1198`) | **MERGED** (`a0a071cb` on `origin/main`) | Shared prefix KV pages across concurrent requests, `PinnedTransfer`, batched GPU DFlash2, `dflash/` reorganization. | Already on `origin/main`. | **Base (`origin/main`)** — already landed. |
| **#1044** (`perf/kv-dma-prefill-bitexact`), **#1054** (`perf/ds41-c4-staged-lm-paged-decode`) | — | **MERGED** (`1c59131b`, `f9047742` on `origin/main`) | Bit-identical live-KV delta restore/save, async DMA, prefill opts; DS4.1 staged layer-major replay & paged decode fast paths. | Already on `origin/main`. | **Base (`origin/main`)** — already landed. |
| **#1041** (`fix/http-edge-caps`) | `refs/pull/1041/head` (`ed800bd3`) | **OPEN** (Ready) | HTTP connection cap (`256` -> `503` + `Retry-After`), `/status/events` subscriber cap (`32` -> `503` with closed-peer eviction), `HttpReadLimits` (`408` deadlines), non-blocking status SSE fan-out (`sse_fanout` outside `sse_mu_`), `queue_ms` vs `prefill_ms` (`admit_timing.h`). | Foundation of `#1104` stack; touches `scheduler.cpp`, `http_server.{h,cpp}`, `sse_emitter.{h,cpp}`. | **Layer 1 / M1 (`feat/ucb-1-scheduler-http-edge`)** for `server/src/server/*`; unit tests in **Layer 3 / M3**. |
| **#1080** (`feat/concurrency-robustness`) | `origin/feat/concurrency-robustness` (`69a93e12`) | **OPEN** (Ready) | Non-blocking `disk_loading` SSD reads (`PlanStatus::loading`), short-prompt backfill (`kMaxDeferredBackfill=4`, `try_dequeue_shorter_than`, `requeue_after`), prefix-aware queue order (`try_dequeue_prefix_aware`, `fast_cached_prefix_len`, `prefix_aware_blocked`), `capture_orphan` leader handoff + orphan-first eviction, non-blocking error/SSE `ClientSendBuffer` drains (`drain_buffer`, `send_or_drain`), `StepResult::state_clean` + `SeqSlotManager::StagedAppends` + `rollback_prefill`, `PagedKvPool::exclusive_block_count` + `retry_blocks.reserve` + `kv_offload_footprint` + `kv_restore_feasible` hysteresis & cooldown backoff, mixed-step failure shedding & batch narrowing (`mixed_prefill_limit` / `mixed_prefill_token_limit`), `retire_slot` prefill-failure timing fix. | Overlaps `scheduler.cpp` & `http_server.*` with `#1041` (resolved, and incorporates post-`8a409f20` `#1080` fixes). Touches `qwen4exp_seq_engine.cpp` on source branch. | **Layer 1 / M1 + Layer 2 / M2 (minus `qwen4exp`):** Core/scheduler/HTTP/KV changes in **M1**; `qwen35`/`deepseek4` `StagedAppends`/`state_clean`/`kv_offload_footprint` wiring in **M2**; unit tests in **M3**. **Omit** `qwen4exp_batch_engine.cpp` (`StepResult::state_clean` defaults to `false`). |
| **#1104** (`perf/conc-sota-polish`) | `refs/pull/1104/head` (`0d8c2f4c`, delta `2121dc9c`) | **OPEN** (Ready; stacked on `#1041 + #1080`) | **Shared parts:** Leader-SRPT prefill ordering & idle long-prefill concentration (`scheduler.cpp`), `SeqEngine::arm_followup_capture` + `KvCache::plan_followup_capture` + `BasicPrefixCaptureTxn::ticket()` + `reserve_inline_snap` tools-boundary fallback (`seq_engine.h`, `kv_cache.*`, `prefix_cache.cpp`, `parallel_prefix_txn.h`), concurrency-scaled `--prefix-cache-slots` (`server_main.cpp`). **Model-tuning parts:** `qwen35_backend.cpp` HW-aware mixed prefill slice defaults (`1024/1536` vs `512/1024`, `time_share_prompt_tokens: 2048`), `qwen35_seq_engine.cpp` `AdaptiveSpecWidth W={2,3}`, `qwen35_target_graph.cpp` UMA zero-copy tail checkpoints. | Stacked on `#1041 + #1080`. | **Split:** **Shared scheduler/`arm_followup_capture`/`--prefix-cache-slots` -> Layer 1 / M1** (with `Qwen35BatchEngine::arm_followup_capture` wiring in **Layer 2 / M2**). **Model-specific slice / `W={2,3}` / UMA-checkpoint tuning -> Deferred** (§6.2 #1, violates R2). |
| **#1138** (`feat/centralized-batching-template`) | `origin/feat/centralized-batching-template` (`288858f1`, `.worktrees/centralized-batching-template`) | **OPEN** (Draft) | Adds `common/concurrency/{batch_step_common.h, pinned_readback.h, moe_batch_policy.h, dense_batch_policy.h}` + `test_batching_templates.cpp`. Fixes 3 validation bugs (`n_vocab` check, `reserve_decode` coverage, `int64_t` overflow) + `Ds4FusedVerifyCache` `stage.release()` leak. Wires `qwen4exp`, `deepseek4`, `qwen35`. | Base `c101cfd1` precedes `#1131`/`#1132` (`harness/` removal). Touches 4 `qwen4exp/*` files. Complements `#1088`. | **Layer 2 / M2 (minus `qwen4exp`):** Integrate all 4 `common/batching/*.h` templates (originally under `common/concurrency/`) and `deepseek4` + `qwen35` wiring (preserving `origin/main` `DenseStepLimitsConfig` defaults); register `test_batching_templates.cpp` in **Layer 3 / M3**. **Exclude** `server/src/qwen4exp/*` edits (defer as downstream patch for `qwen4` session). |
| **#1088** (`perf/ds4-continuous-batching`) | `origin/perf/ds4-continuous-batching` (`e0f65c8f`) | **OPEN** (Draft) | `DeepSeek4` continuous-batching opts: `reset_deepseek4_paged_slot` `ggml_backend_tensor_memset`, `import_deepseek4_paged_slot` contiguous block-run coalescing + direct host/device copy + reusable `host_scratch`, `Ds4PagedGatheredRuntime` shared `rows_by_variant` table, hoisted per-step scratch & async pinned readback. | Scratch hoisting & async pinned readback overlap with `#1138`; `paged_cache.cpp` & `rows_by_variant` are disjoint & complementary. | **Layer 2 / M2:** Integrate complementary `deepseek4_paged_cache.cpp` + `Ds4PagedGatheredRuntime` `rows_by_variant` optimizations alongside `#1138`'s `PinnedReadbackBatch` & `StepPlanScratch`. |
| **#1091** (`feat/golden-concurrency-gate`) | `refs/pull/1091/head` (`2dde5b84`) | **CLOSED** | Adds `harness/golden_concurrency/` (note `harness/` was removed on `origin/main` by `#1131`) + **Tier-0 CPU DST** (`server/test/unit/test_concurrency_dst.cpp` in `check-cpu`). | `harness/` deleted on `origin/main`; `test_concurrency_dst.cpp` is pure C++17 `check-cpu` test. | **Layer 3 / M3 (`feat/ucb-3-tests-dst`):** Adopt `test_concurrency_dst.cpp` (renamed to `test_batching_dst.cpp` in `#1146`, exercising `StagedAppends`/`rollback_prefill`/`exclusive_block_count` too) under `server/test/unit/` and register in `_luce_cpu_cppunit_targets`. Keep `harness/` deleted. |
| **#1105 -> #1121 -> #1135 -> #1139** (`feat/concurrent-kvflash-mode5`, `-think-rewind`, `-hardening-swap`, `feat/kvflash-v6-unified`) | `b337920f` -> `bded0bc1` -> `0dec94b1` -> `fe5292b4` | **OPEN** (4-PR stack on `#1104`) | Sparse-KV residency seam (`KvSlotResidency`), Mode 5 async `hip:1` recall, Think-then-Rewind-to-R (`PrefillOutput::committed_tokens`), GPU paged Q8_0 + K2 archive, post-decode prefix capture, PFlash+DFlash2+Swap-Group hardening (`-853` net LOC cleanup in `#1139`). | Stacked on `#1041 + #1080 + #1104`. | **Downstream Track D (Separate from Prototype):** Do NOT merge 84-file KVFlash v6 stack into this prototype; preserve clean `SlotKv` / `BatchSlotManager` / `BatchEngine` seams so `#1105..#1139` rebase cleanly atop Layers 1–2. |
| **#1137** (`feat/qwen4-35b-a3b`) | `origin/feat/qwen4-35b-a3b` (`771c4b16`, `.worktrees/qwen4-35b-a3b`) | **OPEN** (Draft) | Qwen4-35B-A3B support, 256K QSA + `Q8_0` KV, 10-user concurrency, Strix KV overflow, `Qwen4Codec`, `PreTokenizer::QWEN4`, RDNA4 kernels. | Separate active `qwen4` session. | **EXCLUDED (Zero diff):** Untouched per R2; rebases onto Layer 2 later. |
| **#1090** (`perf/qwen4exp-flash-next`) | `origin/perf/qwen4exp-flash-next` (`fcc62a36`, base `perf/continuous-batching`) | **OPEN** (Draft, **CONFLICTING**) | `qwen4exp` Flash-Next batched QSA staging, PLE lookahead, dirty-tail prefix save/restore (`PinnedTransfer` already landed via `#1079`). | Conflicting; `qwen4exp`-specific + obsolete base. | **EXCLUDED (Zero diff):** Untouched per R2 (`qwen4`-specific). |
| **#1094**, **#1108**, **#1040** (`qwen4exp` PRs) | `cb380870`, `5eb53e5d`, `563ad2a1` | **OPEN** | QSA indexer recall (`#1094`), `qwen4exp` `arm_followup_capture` (`#1108`, stacked on `#1104`), snapshot pruning after swap release (`#1040`). | All `qwen4exp`-specific (`#1108` consumes `BatchEngine::arm_followup_capture` from Layer 1). | **EXCLUDED (Zero diff):** Untouched per R2; Layer 1 provides `BatchEngine::arm_followup_capture` so `#1108` rebases cleanly. |
| **#1109 -> #1110 -> #1111 -> #1112** (`feat/inkling2-*`) | `bf301c0c` / `e76720a7` | **OPEN** (4-PR stack) | Inkling 2 Mini 2DSD, `Inkling2SeqEngine`, `SlotKv v2`, 3-tier KVFlash, Wave32 WMMA tree attention. | `SlotKv` usage in `#1111` requires `SlotKv` extensions to stay backward-compatible. | **Downstream Model Track (Out of Scope):** Untouched; preserve `SlotKv` compatibility via default virtual method implementations. |
| **#730**, **#135**, **#381**, **#544**, **#543** | various | **OPEN** (stale drafts) | `#730` feature ring in prefix checkpoints (superseded on `origin/main` by `#1079`'s `dflash_feature_ring`); `#135` pre-`BatchEngine` `dflash/` multi-request scheduler; `#381` cache capacity refactor; `#544` HTTP exposure/auth boundaries; `#543` spec contract. | Stale / pre-`BatchEngine` or orthogonal. | **Superseded / Orthogonal — Documented only:** `#730` & `#135` superseded by `BatchEngine` + `#1079`; `#381`/`#543`/`#544` remain separate orthogonal PRs. |
| **Closed prototypes** (`#1002`–`#1012`, `#1038`, `#1071`–`#1073`, `#1086`, `#1102`, `#1106`, `#973`, `#975`, `#985`, `#1098`) | — | **CLOSED** | Earlier `kvflash/*` Mode 4/5/Think-Rewind prototypes (`#1002`–`#1012`, `#1038`, `#1071`–`#1073`, `#1086`, `#1102`, `#1106`), closed telemetry/verify prototypes (`#973`, `#975`, `#985`), and closed Inkling2 omnibus (`#1098`). | Superseded by `#1105..#1139`, `#1041`, `#979`, and `#1109..#1112`. | **Superseded — Historical record only:** Do not resurrect. |

---

### 2.2 3-Layer Local Branch Structure & Downstream Rebase Targets

The prototype is structured as three clean, stacked local branches off `origin/main` (`5e84c5d3`), matching Milestones M1–M3 1:1 (local branches only; remote PRs are never mutated):

1. **Layer 1 / M1 — `feat/ucb-1-scheduler-http-edge`** (based on `origin/main`):
   - Consolidates `#1041` (`admit_timing.h`, HTTP connection/SSE edge caps, `HttpReadLimits`, `queue_ms`), `#1080` core/scheduler/HTTP/KV (`PlanStatus::loading`, non-blocking `disk_loading` + backfill + prefix-aware queue, `capture_orphan` handoff + orphan-first eviction, `ClientSendBuffer` non-blocking error/SSE drains, `StepResult::state_clean` + `StagedAppends` + `rollback_prefill`, `exclusive_block_count` + `kv_offload_footprint` + hysteresis `kv_restore_feasible` + cooldown backoff, mixed-step shedding & batch narrowing), `#1104` shared parts (leader-SRPT prefill ordering, idle long-prefill wave concentration, `arm_followup_capture` / `plan_followup_capture` / tools-boundary deep fallback, concurrency-scaled `--prefix-cache-slots`), and M1 zero-alloc optimizations (`StepValidationScratch` + `uint8_t stack[128]` fast-path in `validate_step_result`, `plan_prefill_slices_in_place`, hoisted `BatchSlotManager::topups_`).
2. **Layer 2 / M2 — `feat/ucb-2-batching-templates-engines`** (stacked on Layer 1):
   - Consolidates `#1138` (`batch_step_common.h`, `pinned_readback.h`, `moe_batch_policy.h`, `dense_batch_policy.h`, plus `Qwen35BatchEngine` & `DeepSeek4BatchEngine` wiring; excluding `qwen4exp/*`), `#1088` (`deepseek4_paged_cache.cpp` & `Ds4PagedGatheredRuntime::rows_by_variant`), M1/M2 wiring in `Qwen35BatchEngine` & `DeepSeek4BatchEngine` (`StagedAppends`, `state_clean`, `kv_offload_footprint`, `arm_followup_capture`), and hoisted `copy_penalty_history()` scratch in `qwen35_batch_engine.cpp`, keeping all per-model tuning constants equal to `origin/main`.
3. **Layer 3 / M3 — `feat/ucb-3-tests-dst` & `feat/unified-continuous-batching`** (stacked on Layer 2):
   - Consolidates `#1041`, `#1080`, and `#1138` unit tests plus `#1091`'s Tier-0 CPU deterministic simulation test (`server/test/unit/test_concurrency_dst.cpp`, renamed to `server/test/unit/test_batching_dst.cpp` in `#1146`), registers `test_batching_templates` in `_luce_cpu_ctest_names` and the DST target in `_luce_cpu_cppunit_targets`, and verifies all optimizations with objective checks and before/after microbenchmarks.

#### Downstream Rebase Targets

- **`qwen4` session (`#1137`, `#1094`, `#1108`, `#1040`, plus `#1138`'s deferred 4-file `qwen4exp` wiring):** Rebases cleanly onto **Layer 2** (`feat/ucb-2-batching-templates-engines`). Layer 1 already supplies `BatchEngine::arm_followup_capture` (consumed by `#1108`) and `StepResult::state_clean = false` default, and Layer 2 supplies `moe_batch_policy.h` (`plan_moe_batch_split`, `RaggedSlotMaskLayout`) and `pinned_readback.h`.
- **KVFlash v6 stack (`#1105 -> #1121 -> #1135 -> #1139`):** Rebases cleanly onto **Layer 1 / Layer 2** because `SlotKv`, `BatchSlotManager`, `PagedKvPool`, `PagedKvOffload`, and `qwen35` eviction/residency loops preserve their seams.
- **Inkling2 stack (`#1109 -> #1110 -> #1111 -> #1112`):** Rebases cleanly because `SlotKv::exclusive_block_count` provides a default inline implementation (`owned_block_count`), so external `SlotKv` implementations continue compiling without modification.

---

## 3. Shared Architecture & Seams

### 3.1 `BatchEngine` / `SlotKv` Architectural Boundary

- `BatchEngine` (`server/src/common/batching/batch_engine.h`) remains the **sole** boundary between `HttpServer::scheduler_loop()` and model engines:
  - Above `BatchEngine` (`server/src/server/*`): admission policy, HTTP/SSE edge limits, queue reordering/backfill, prefix capture/disk coordination, step planning (`plan_prefill_slices_in_place`), step protocol validation (`validate_step_result`), and victim ranking / backoff policy. Nothing above `BatchEngine` knows block tables, graph shapes, pinned stages, or device backends.
  - Below `BatchEngine` (`server/src/common/batching/*` + per-model engines): `PagedKvPool` physical block allocation/refcounting, `BatchSlotManager` host slot lifecycle/headroom/rollback, centralized batching templates (`batch_step_common.h`, `pinned_readback.h`, `moe_batch_policy.h`, `dense_batch_policy.h`), and backend graph execution. Nothing below `BatchEngine` knows sockets, HTTP headers, or SSE formatting.
- **Single-thread invariant:** All `BatchEngine`, `BatchSlotManager`, and `PagedKvPool` methods are called exclusively from `LuceEngine`'s single serving thread (`scheduler_loop`), making hoisted scratch vectors (`validation_scratch`, `topups_`, `StepPlanScratch`, `verify_penalty_scratch_`) race-free without locks.
- **Backward-compatibility invariants for untouched engines (`qwen4exp`, `inkling2`):**
  - New `BatchEngine` virtual methods (`arm_followup_capture`, `kv_offload_footprint`) provide safe inline defaults.
  - `StepPlanLimits` field order and types remain unchanged so existing 4-arg and 6-arg aggregate brace-initializers in `Qwen4ExpBatchEngine::step_plan_limits()` compile unchanged.
  - `StepResult::state_clean` defaults to `false`, so untouched engines never opt into prefill-shedding retry unless they explicitly guarantee clean rollback via `BatchSlotManager::StagedAppends`.
  - `SlotKv::exclusive_block_count` provides a default inline fallback (`owned_block_count`), overridden by `PoolSlotKv` to delegate to `PagedKvPool::exclusive_block_count`.

### 3.2 Module Layout

- **`server/src/common/batching/` (M1 core + M2 centralized templates):**
  - `batch_engine.h` (M1): `plan_prefill_slices_in_place` (alongside preserved `plan_prefill_slices_into` / `plan_prefill_slices`), `StepValidationScratch` + `validate_step_result` (scratch overload + `uint8_t stack[128]` fast-path), `StepResult::state_clean`, `KvOffloadFootprint`, `arm_followup_capture`.
  - `paged_kv_pool.{h,cpp}` (M1): `exclusive_block_count` (`seq_refcount == 1 && pin_refcount == 0`), pre-reserved `retry_blocks` in `extend_block_table()` for allocation-free `StagedAppends` rollback.
  - `slot_kv.h` (M1): `SlotKv::exclusive_block_count` with default fallback; `PoolSlotKv` override.
  - `batch_slot_manager.{h,cpp}` (M1): `rollback_prefill`, `StagedAppends`, `kv_offload_footprint`, hysteresis `kv_restore_feasible`, hoisted `topups_` in `protect_decode_headroom()`, preserved `PenaltyHistoryView` / `penalty_history_view()` / `copy_penalty_history()`.
  - `batch_step_common.h`, `pinned_readback.h`, `moe_batch_policy.h`, `dense_batch_policy.h` (M2): centralized step-plan validation/growth reservation, single-sync dedicated-stage pinned readback, MoE split & ragged-slot policy, and dense step-limit/batch-shape policies.
- **`server/src/common/kv/` (M1):**
  - `kv_cache.{h,cpp}`, `prefix_cache.{h,cpp}`, `parallel_prefix_txn.h`: `PlanStatus::loading`, `read_done()`, `has_active_read()`, `fast_cached_prefix_len()`, `plan_followup_capture()`, `BasicPrefixCaptureTxn::ticket()`, `reserve_inline_snap()` tools-boundary deep fallback.
- **`server/src/server/` (M1):**
  - `admit_timing.h`, `sse_emitter.{h,cpp}`: `queue_s` / `queue_ms` vs `prefill_s` / `prefill_ms`.
  - `http_server.{h,cpp}`: `HttpReadLimits` (`408` deadlines), `kMaxConnections = 256` (`503` + `Retry-After: 1`), `kMaxStatusSubscribers = 32` (`503` + closed-peer eviction), `sse_fanout` outside `sse_mu_`, `arrived_at`, `try_dequeue_prefix_aware`, `try_dequeue_shorter_than`, `requeue_after`.
  - `scheduler.cpp`: bounded admission loop, `disk_loading` side queue, deferred short-prompt backfill, prefix-aware queue ordering with `prefix_aware_blocked` fallback, `capture_orphan` leader handoff + orphan-first eviction, leader-SRPT prefill ordering & idle long-prefill wave concentration, `arm_followup_capture`, shared-block offload victim ranking + suspend cooldown (`4, 8, 16, 32` steps), clean mixed-step prefill shedding + batch narrowing (`mixed_prefill_limit` / `mixed_prefill_token_limit`), zero-alloc `plan_prefill_slices_in_place` + `validate_step_result(..., validation_scratch)`.
  - `server_main.cpp`: concurrency-scaled `--prefix-cache-slots` (`std::clamp(max_concurrency * 3, cap, 64)` when not explicitly set via CLI).

---

## 4. Explicit Exclusion Boundaries (Zero Diff vs. `origin/main`)

- **`qwen4` / `qwen4exp`-specific paths (MUST remain untouched):**
  - `server/src/qwen4exp/**`
  - `server/deps/llama.cpp/ggml/src/ggml-cuda/qwen4exp*` and `qsa*`
  - `share/model_cards/qwen4*`, `share/model_cards/qwen3.8-flash-next*`
  - `server/docs/QWEN4EXP.md`
  - `server/test/*qwen4*`, `server/test/**/*qwen4*`
  - Any `Qwen4Codec` / `PreTokenizer::QWEN4` changes in `chat_codec.cpp`, `tokenizer.{h,cpp}`, `backend_factory.cpp`, `feature_gate.cpp`.
- **Per-model concurrency tuning (MUST remain equal to `origin/main`):**
  - `server/src/qwen35/qwen35_backend.cpp` (`2048`/`4096`/`8192` prefill limits; no `#1104` HW-aware slice tuning).
  - `server/src/qwen35/batching/qwen35_batch_engine.cpp` (`AdaptiveSpecWidth` `{4, 6, 8, fixed_chain_.width}`; no `W={2,3}` or `time_share_prompt_tokens = 2048` overrides).
  - `server/src/qwen35/qwen35_target_graph.cpp` / `server/src/internal.h` (no `#1104` UMA `pinned_full_blocks` layout change).
  - `server/src/common/feature_gate.cpp` & `share/model_cards/*.json` (no changes to `max_concurrency` ceilings or default KV quant types).

---

## 5. Low-Hanging-Fruit Optimizations & Follow-Up Notes

### 5.1 Implemented Low-Hanging-Fruit Optimizations

1. **Zero-alloc `validate_step_result` (`batch_engine.h`, `scheduler.cpp`, M1):**
   - Added `StepValidationScratch` (`std::vector<uint8_t> flags`) and 4-arg `validate_step_result(..., scratch)` wired into `scheduler_loop`, plus a `uint8_t stack[128]` fast-path in the 3-arg compatibility wrapper (`slot_count <= 128` -> zero heap allocation even without caller scratch). Both share `detail::validate_step_result_with_flags` for bit-identical protocol error messages.
2. **Zero-alloc `plan_prefill_slices_in_place` (`batch_engine.h`, `scheduler.cpp`, M1):**
   - Preserves `plan_prefill_slices_into(const ...)` and `plan_prefill_slices(...)` intact for existing `const` callers; adds `plan_prefill_slices_in_place(scratch_ordered, limits, out_slices, round_robin_start)` using `std::sort` on the strict total order `(order, slot)` (eliminating both the `sorted` vector copy and `std::stable_sort`'s temporary buffer allocation) and wired into `scheduler_loop`.
3. **Hoisted `BatchSlotManager::topups_` (`batch_slot_manager.{h,cpp}`, M1):**
   - Moved `protect_decode_headroom()`'s `std::vector<TopUp>` to a pre-reserved member `topups_` on `BatchSlotManager`, eliminating a heap allocation on every `admit()`.
4. **Hoisted `copy_penalty_history()` scratch in `Qwen35BatchEngine` (`qwen35_batch_engine.{h,cpp}`, M2):**
   - Reuses existing `BatchSlot::copy_penalty_history()` with a hoisted buffer at the two remaining sampled-verify walk sites (`qwen35_batch_engine.cpp:1825, 1899`).
5. **Consolidated `#1138` + `#1088` engine scratch & single-sync pinned readback (M2):**
   - `StepPlanScratch` + `validate_step_plan()` + `build_decode_reserve_growth()`, hoisted `chain_lanes_` / `prefill_segments_`, `PinnedReadbackBatch` over a dedicated readback `PinnedStage`, `Ds4FusedVerifyCache::destroy()` `stage.release()` fix, `reset_deepseek4_paged_slot` `ggml_backend_tensor_memset`, `import_deepseek4_paged_slot` block-run coalescing + reusable `host_scratch`, and `Ds4PagedGatheredRuntime` shared `rows_by_variant` table.

### 5.2 Larger Optimization Opportunities (Follow-Up Notes Only)

1. **Per-model concurrency tuning (`#1104` deferred):**
   - Hardware-aware discrete vs. UMA mixed prefill slice defaults (`R9700: 1024/1536`, `Strix UMA: 512/1024`), `time_share_prompt_tokens`, `AdaptiveSpecWidth W={2,3}`, and UMA tail-only prefix checkpoints (`pinned_full_blocks`).
2. **`qwen4exp` wiring of `moe_batch_policy.h` & `pinned_readback.h` (`#1138` + `#1137`):**
   - Wire `plan_moe_batch_split` (~5x cross-GPU split reduction under remote KV overflow), `RaggedSlotMaskLayout` 1-D `mask_all`, and `PinnedReadbackBatch` into `server/src/qwen4exp/*` once the parallel `qwen4` session merges.
3. **Sparse-KV residency & Think-Rewind (`#1105 -> #1121 -> #1135 -> #1139`):**
   - Integrate `KvSlotResidency`, Mode 5 async `hip:1` recall, GPU K2 archive, post-decode prefix capture, and Mix swap-group hardening after the base continuous batching stack lands.
4. **Prefill admission pipelining & multi-disk-read slots (`#1080` limits):**
   - Allow more than one concurrent disk prefix read or preempt a completed disk read behind an unrelated deferred prompt; add a bounded non-blocking `/status/events` queue so slow browsers are not dropped on transient bursts.
5. **Radix / zero-copy shared prefix page table in `PagedKvPool` + `PrefixCache`:**
   - Move from copied host checkpoints toward native copy-on-write radix blocks across `qwen35` and `deepseek4`.
