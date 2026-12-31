# Final Technical Audit — Lucebox Issue #318

- **Repository:** `https://github.com/Luce-Org/lucebox`
- **Fork:** `https://github.com/Pranshu10khtk/lucebox`
- **Local clone:** `luncbox/`
- **Issue:** `https://github.com/Luce-Org/lucebox/issues/318`
- **Related PRs:** `#459` (`cbaf5486`) and `#486` (`ad69d12d`)
- **Audited report:** `docs/contributions/issue-318-investigation-report.md`
- **Mode:** Strictly read-only code audit (zero C++ source modifications, no commits, no pushes)

---

## 1. Executive Summary

This independent audit confirms that the **original Issue #318 stride hypothesis is incorrect**, that **no C++ bug was confirmed in the current vendored `ggml` code**, and that **no production C++ changes exist on your branch yet**.

Key takeaways:
- **Git state is clean and safe:** branch `investigate/gguf-loader-318` is at `0f96f59468a5ab52ddc8847cfe11d4becc478218`, synced `0 ahead / 0 behind` with `upstream/main`. `origin` points to your fork; `upstream` points to `Luce-Org/lucebox`. Only `docs/contributions/` is untracked.
- **No `Q5_K` size/stride defect exists on `HEAD`:** `ggml_nbytes()` computes `21,626,880` bytes for `blk.56.ssm_out.weight` (`Q5_K [6144, 5120]`), matching Python `gguf` v0.19.0 exactly.
- **PR #459** (`cbaf5486`) fixed overflow safety (for #438) and added four-operand diagnostics (`gguf_bounds_error()`), **not** tensor-size math.
- **PR #486** (`ad69d12d`) replaced the uncached external submodule `b896cf69676b0669b8cee3db67e311052064175e` with a newer vendored `ggml` snapshot.
- **Real independent hardening defects exist** in `HEAD` (including a Windows blind spot in `qwen35/gguf_target_loader.cpp:1000-1031` and naive `off + sz > file_size` checks in `moe_expert_compute_ipc.cpp:608-610` and `laguna_backend.cpp:3120-3122`), plus two minor issues newly spotted by this audit (`meta_ctx` error-path leak in `qwen35/gguf_target_loader.cpp:498-578` and `offset + length` wrap in `gguf_mmap.h:213`).
- **Final contribution verdict:** **`ROOT CAUSE NOT CONFIRMED`** (for Issue #318 itself — no PR claiming to fix #318 should be opened until reproduced with PR #459's diagnostics).

---

## 2. Original Bug Explanation

Issue #318 reported that `dflash_server` at commit `c95dfca` (May 30, 2026) failed to load `unsloth/Qwen3.6-27B-GGUF` (`Qwen3.6-27B-Q4_K_M.gguf`, 851 tensors, `16,817,244,384` bytes) on Ubuntu ARM64 / NVIDIA GB10 / CUDA 13.0 with:

```text
target load: tensor 'blk.56.ssm_out.weight' overflows file
```

Reported Python `gguf` v0.19.0 verification showed:
- `blk.56.ssm_out.weight`: type `Q5_K`, shape `[6144, 5120]`, `data_offset = 15,038,670,688`, `n_bytes = 21,626,880`, `end = 15,060,297,568`.
- Last tensor `blk.63.post_attention_norm.weight`: `end = 16,817,244,384` = exact file size (0-byte gap).
- Issue #259 loaded a similar `Qwen3.6-27B-Q4_K_M.gguf` with 850 tensors on a V100.

Because the old check printed only `"overflows file"`, none of the four numeric operands (`data_off`, `tensor_off`, `size`, `file_size`) were visible in the log.

---

## 3. Technical Background

- **GGUF:** Binary file layout: magic (`GGUF`), version (`3`), `n_tensors`, `n_kv`, KV metadata pairs (including optional `general.alignment`, default `32`), tensor-info table, padding to `alignment`, and contiguous binary tensor data section.
- **Tensors:** Up to 4D arrays (`GGML_MAX_DIMS = 4`) described by element counts `ne[0..3]`, type (`ggml_type`), byte strides `nb[0..3]`, and relative data-section offset `offset`.
- **`Q5_K` quantization:** Groups `QK_K = 256` weights per super-block (`block_q5_K`):
  - `d` + `dmin` (`2 * ggml_half`) = `4` bytes
  - `scales[K_SCALE_SIZE]` (`K_SCALE_SIZE = 12`) = `12` bytes
  - `qh[QK_K / 8]` = `32` bytes
  - `qs[QK_K / 2]` = `128` bytes
  - Total: **`176` bytes / 256 weights** (5.5 bits/weight).
- **Strides & `ggml_nbytes()`:**
  - `nb[0] = ggml_type_size(type)` (`176`)
  - `nb[1] = nb[0] * (ne[0] / blck_size)` (`176 * 24 = 4,224`)
  - `nb[2] = nb[1] * ne[1]` (`21,626,880`), `nb[3] = nb[2] * ne[2]` (`21,626,880`)
  - `ggml_nbytes() = (ne[0] * nb[0] / blck_size) + sum_{i=1..3} (ne[i] - 1) * nb[i]`
- **File-boundary validation:** `gguf_init_from_file()` with `no_alloc = true` checks sequential `ti.offset == ctx->size`, **not** `ctx->offset + ctx->size <= file_size`. Loaders must verify bounds themselves before reading from mmap/disk.

---

## 4. Historical Code Investigation

### Git State Summary (Phase 1)

| Check | Result |
| :--- | :--- |
| Working directory | `C:\Users\sonsp\OneDrive\Desktop\openSourceCode` (repo in `luncbox/`) |
| Branch | `investigate/gguf-loader-318` |
| Status | Clean tracked tree; `?? docs/contributions/` only |
| `origin` | `https://github.com/Pranshu10khtk/lucebox.git` (user fork) |
| `upstream` | `https://github.com/Luce-Org/lucebox.git` |
| `HEAD` vs `upstream/main` | `0` ahead / `0` behind (`0f96f59468a5ab52ddc8847cfe11d4becc478218`) |
| Ancestry | `c95dfca`, `cbaf5486` (#459), and `ad69d12d` (#486) are all ancestors of `HEAD` |

### Submodule & Snapshot Comparison

- **At `c95dfca` (May 30, 2026):** `server/deps/llama.cpp` was git submodule commit `b896cf69676b0669b8cee3db67e311052064175e` from `https://github.com/Luce-Org/llama.cpp-dflash-ggml.git` (`luce-dflash`). `.git/modules` is empty locally, so **the old `ggml` code cannot be inspected or diffed offline**.
- **At `HEAD` (`0f96f594`):** `server/deps/llama.cpp/VENDOR.md` documents vendorized `lucebox-ggml@6fbe72d67069136bbd370be703e1d4f441b5e942` + cherry-picked PR `#35` (`0fe65d9354b7c5da52a7741d2e37ba85f0d0c925`).
- **`ad69d12d..HEAD` diff on `gguf.cpp`:** Added 64 KiB buffered reader (`kBufSize`, `logical_pos`, `tell()`, `align_to()`), hash-map duplicate checks, empty-key check, `general.alignment` `GGUF_TYPE_UINT32` check, and `ne[j] <= 0` check. **No changes** to `nb[]`, `ggml_nbytes()`, `gguf_get_tensor_size()`, `gguf_get_tensor_offset()`, or `block_q5_K`.

---

## 5. PR #459 Analysis (`cbaf5486`)

- **Title:** `fix(gguf): overflow-safe diagnostic tensor bounds check across loaders (#459)` (Jun 29, 2026)
- **Changed files (5):** `server/src/common/gguf_bounds.h` (new), `draft_gguf_loader.cpp`, `laguna_target_loader.cpp`, `gguf_target_loader.cpp`, `server/test/test_server_unit.cpp` (now `server/test/unit/test_server_unit.cpp`).
- **What it changed:**
  - Replaced naive `off + sz > mm.len` (vulnerable to `size_t` wraparound, Issue #438) with subtraction-based `gguf_tensor_in_file()`.
  - Added `gguf_bounds_error()` printing `data_off`, `tensor_off`, `size`, `end` (or `"overflow"`), `file_size`, tensor name, and type.
  - Migrated all three loaders to `common/gguf_mmap.h` (`GgufMmap`).
- **Did it fix #318's math?** **No** — it only improved overflow safety, RAII cleanup, and diagnostics.

---

## 6. PR #486 Analysis (`ad69d12d`)

- **Title:** `vendorize llama.cpp ggml-only (#486)` (Jul 8, 2026)
- Removed `.gitmodules` and vendorized the `ggml` subset (`LICENSE`, `common/jinja`, `common/log.h`, `common/unicode.*`, `ggml`, `gguf-py`).
- Could have incidentally replaced an older `ggml` defect in `b896cf69676b`, **but that remains a hypothesis** because `b896cf69676b` is not available locally.

---

## 7. Root-Cause Findings

### Confirmed
- `gguf_get_tensor_size()` reads `ctx->info[tensor_id].t`, **not** `meta_ctx` (`gguf.cpp:1173-1176`).
- `gguf.cpp:801-806` computes `nb[]` uniformly with no SSM-specific logic.
- `ggml_nbytes()` for `Q5_K [6144, 5120]` equals **`21,626,880` bytes**, matching Python `gguf` v0.19.0.
- `15,038,670,688 + 21,626,880 = 15,060,297,568 < 16,817,244,384` (margin `1,756,946,816` bytes, ~1.64 GiB).
- `size_t` / `off_t` are 64-bit on Ubuntu ARM64 (`LP64`); 32-bit truncation cannot explain an error at 15.04 GB.
- One extra tensor (851 vs 850) shifts `data_off` by only ~49–64 bytes for its info entry (plus its aligned payload), nowhere near 1.76 GB.
- The buffered `stdout` line `[loader] eos_id=248046 eos_chat_id=-1` appearing after `stderr` failure confirms steps 1–3 passed and step 4 (`off + sz > mm.len`) triggered at `c95dfca:server/src/qwen35/gguf_target_loader.cpp:649-652`.

### Unverified Hypotheses
- Whether `b896cf69676b` differed in `gguf.cpp`, `ggml.c`, or `block_q5_K`.
- Whether the server binary opened a truncated/different file than Python checked.
- Whether the 851st tensor in `unsloth/Qwen3.6-27B-GGUF` triggers a non-size-math edge case in the old submodule.
- Whether Issue #318 still reproduces on `HEAD` (`0f96f594`).

---

## 8. Source-Code Audit (Complete Call Chain)

Repo-wide counts in `server/src/`: **138** references to `gguf_get_{tensor_size,tensor_offset,data_offset}` and **46** references to `gguf_tensor_in_file` / `gguf_bounds_error`.

| File & Lines | Function | Behavior | Finding | Severity |
| :--- | :--- | :--- | :--- | :--- |
| `server/src/common/gguf_bounds.h:32-38` | `gguf_tensor_in_file` | Guarded subtraction against `file_size - data_off` | Mathematically overflow-safe | OK |
| `server/src/common/gguf_bounds.h:44-69` | `gguf_bounds_error` | Guarded `SIZE_MAX - x` sum before printing `end` | Overflow-safe; handles null name/type | OK |
| `server/deps/llama.cpp/ggml/src/gguf.cpp:801-841, 1173-1176` | `gguf_init_from_file_ptr`, `gguf_get_tensor_size` | Uniform `nb[]`, `gr.align_to()`, sequential `ti.offset == ctx->size`, reads `ctx->info[id].t` | Does not check `ctx->offset + ctx->size <= file_size` when `no_alloc=true` (by design; callers must check) | OK |
| `server/deps/llama.cpp/ggml/src/ggml.c:920-926, 1485-1508` | `type_traits`, `ggml_nbytes` | `Q5_K`: `blck_size=256`, `type_size=176`; exact stride sum | Correct for `[6144, 5120]` (`21,626,880`) | OK |
| `server/src/common/lora.cpp:309-321` | LoRA loader | Checks `sz == ggml_nbytes(t)` + `gguf_tensor_in_file` + `gguf_bounds_error` | Best-practice reference implementation | OK |
| `server/src/nemochonk/nemochonk_loader.cpp:2460-2470` | NemoChonk loader | Checks `gguf_tensor_in_file` + `file_size == ggml_nbytes(t)` + `gguf_bounds_error` | Best-practice reference implementation | OK |
| `server/src/deepseek4/deepseek4_dspark.cpp:313-321` | DSpark loader | Uses `gguf_tensor_in_file` + `gguf_bounds_error` | Safe | OK |
| `server/src/deepseek4/deepseek4_loader.cpp:3317-3329` | DeepSeek4 loader | Uses `gguf_tensor_in_file` + `gguf_bounds_error` | Safe | OK |
| `server/src/qwen35/gguf_target_loader.cpp:1054-1081` | `load_target_gguf_partial` (main) | Uses `GgufMmap`, `gguf_tensor_in_file`, `gguf_bounds_error` | Safe (optional defense: also check `sz == ggml_nbytes(t)` like LoRA/NemoChonk) | Low |
| `server/src/qwen35/gguf_target_loader.cpp:1000-1031` | `load_target_gguf_partial` (`metadata_only`) | Wraps `off + sz > file_len` in `#if !defined(_WIN32)`; emits generic `"has invalid file range"` | **Skips EOF bounds check on Windows**; duplicates helper | **Medium** |
| `server/src/common/moe_expert_compute_ipc.cpp:608-610` | `make_layer_expert_file_data` | `off = data_start + rel_off; if (off + sz > file_size) return {};` | **Vulnerable to `size_t` overflow wraparound** | **Medium** |
| `server/src/laguna/laguna_backend.cpp:3120-3122` | `LagunaBackend::build_hybrid_storage_from_file` | `off = data_start + rel_off; if (off + sz > file_size) return {};` | **Vulnerable to `size_t` overflow wraparound** | **Medium** |
| `server/src/common/vision/mmproj_file.cpp:52-58` | `MmprojFile::load` | Calls `staging.resize(size)` before validating file bounds | Large malformed tensor allocates before failing `fread` | **Low–Medium** |
| `server/src/qwen35/gguf_target_loader.cpp:498-578` | `load_target_gguf_partial` (validation) | Early error returns call `gguf_free(gctx)` without freeing `meta_ctx` (ownership moves to `out.ctx` at line 581) | Minor memory leak on malformed GGUF metadata | **Low** |
| `server/src/common/gguf_mmap.h:213` | `GgufMmap::advise_willneed` | `if (offset + length > size_) length = size_ - offset;` | `offset + length` can wrap if caller passes huge `length` | **Low** |
| `server/src/qwen35/gguf_target_loader.cpp:1209` | `read_f32` (`ssm_gate_ba`) | `it->second.first + bytes <= mm_len` | Already bounded by prior `gguf_tensor_in_file` + `second >= bytes` | Low (style) |

*(Note: `server/src/common/gguf_mmap.h:187-192` is the exact POSIX `query_file_identity_handle` block — correcting the minor `191-196` reference in `issue-318-investigation-report.md`.)*

---

## 9. Code Changes Reviewed

| File | Status | Evaluation |
| :--- | :--- | :--- |
| All C++ source/header/test files | **Unchanged** | Appropriate — avoids speculative edits and uncompiled changes |
| `docs/contributions/issue-318-investigation-report.md` | Created earlier | Technically sound; minor line-number nitpick (`gguf_mmap.h:191-196` → `187-192`) and two newly discovered low findings noted here |
| `docs/contributions/issue-318-final-audit.md` | Created now | This audit report |

No regressions, no duplicated C++ code, no style violations, and no changes to other backends or model architectures were introduced.

---

## 10. Test Results

### Executed (Python 3.13.5 independent verification)

| Test Case | Result |
| :--- | :--- |
| Normal `F32 [128, 64, 1, 1]` size | **PASS** (`32768`) |
| `Q5_K [6144, 5120, 1, 1]` size | **PASS** (`21626880`) |
| `blk.56.ssm_out.weight` offset & EOF margin | **PASS** (margin `1756946816`, both 32-byte aligned) |
| Exact EOF & +1 byte boundaries | **PASS** (5/5 assertions) |
| 64-bit integer overflow wraparound (5 cases) | **PASS** (all rejected) |
| Invalid metadata (`data_off > file_size`, zero dim, non-multiple of `blck_size`) | **PASS** |
| Synthetic GGUFv3 binary (`F32[8]` + `Q5_K[256, 2]`) valid & 1-byte truncated | **PASS** (`data_off=128`, `t0=32`, `t1=352`, `file=512`, truncated rejected) |
| `gguf_mmap.h:213` wrap check (`length = UINT64_MAX - 50`) | **CONFIRMED WRAPS** (`wraps=True`) |

### Not Executed (Environment Limitations)
- **C++ compilation & `test_server_unit`:** `C:\MinGW\bin\g++.exe` fails to launch (`{Illegal System DLL Relocation}`); `cmake`, `ninja`, `clang++`, `cl`, and `ctest` are not installed.
- **Original 16.82 GB `Qwen3.6-27B-Q4_K_M.gguf`:** Not downloaded locally.
- **CUDA / HIP / Linux ARM64 runtime:** Unavailable on this Windows machine.

Existing C++ tests inspected (not run):
- `server/test/unit/test_server_unit.cpp:22548-22608`: `test_gguf_tensor_in_file_bounds` and `test_gguf_bounds_error_reports_operands`.

---

## 11. Security and Memory Safety Findings

- **Overflow protection:** `gguf_tensor_in_file()` and `gguf_bounds_error()` are mathematically overflow-safe and underflow-safe.
- **Remaining wraparound risks (Medium):** `moe_expert_compute_ipc.cpp:608-610` and `laguna_backend.cpp:3120-3122` still do `off + sz > file_size`. On a crafted GGUF, `off + sz` wraps below `file_size`, letting `file_bytes + off` point out of bounds.
- **Windows validation gap (Medium):** `qwen35/gguf_target_loader.cpp:1000-1025` skips EOF checks on `_WIN32` in `metadata_only` mode.
- **Pre-validation allocation (Low–Medium):** `mmproj_file.cpp:52-58` allocates `staging.resize(size)` before validating file size.
- **Error-path leak (Low):** `qwen35/gguf_target_loader.cpp:498-578` omits `ggml_free(meta_ctx)` on several early error returns before `out.ctx = meta_ctx` at line 581.
- **Prefetch hint overflow (Low):** `gguf_mmap.h:213` uses `offset + length > size_`.
- **0-byte mmap:** `CreateFileMappingA` (Windows) and `mmap` (POSIX) both fail cleanly on empty files.
- **Large files (> 4 GiB):** Safe on 64-bit `LP64` Linux and 64-bit Windows (`_ftelli64` / `ftello` / 64-bit `size_t`).

---

## 12. Compatibility Findings

- **Code changes:** None — zero compatibility impact on Qwen35, other architectures, quantized/non-quantized tensors, CUDA, HIP, CPU, Linux, Windows, ARM64, or x86_64.
- **Existing `gguf_bounds.h`:** Pure header-only standard C++ (`<cstddef>`, `<cstdint>`, `<string>`) — portable across all listed platforms and backends.
- **Note on `metadata_only`:** Windows currently lacks the EOF bounds check in `gguf_target_loader.cpp:1016-1019` (POSIX checks `stat`).

---

## 13. Problems Discovered (Summary)

| Priority | Location | Issue |
| :--- | :--- | :--- |
| **Medium** | `server/src/qwen35/gguf_target_loader.cpp:1000-1031` | `metadata_only` skips EOF check on `_WIN32`, duplicates bounds check, generic error string |
| **Medium** | `server/src/common/moe_expert_compute_ipc.cpp:608-610` | Naive `off + sz > file_size` (can wrap) |
| **Medium** | `server/src/laguna/laguna_backend.cpp:3120-3122` | Naive `off + sz > file_size` (can wrap) |
| **Low–Medium** | `server/src/common/vision/mmproj_file.cpp:52-58` | Allocates `staging.resize(size)` before file-bounds validation |
| **Low** | `server/src/qwen35/gguf_target_loader.cpp:498-578` | `meta_ctx` not freed on early metadata validation errors |
| **Low** | `server/src/common/gguf_mmap.h:213` | `offset + length > size_` can wrap in `advise_willneed()` |
| **Low** | `docs/contributions/issue-318-investigation-report.md` | Minor line-number citation (`gguf_mmap.h:191-196` → `187-192`) |

---

## 14. Recommended Corrections

1. **For Issue #318:** Run current `main` (`0f96f594`) on the original 851-tensor `Qwen3.6-27B-Q4_K_M.gguf` file and capture the exact `gguf_bounds_error()` output (or inspect the uncached `b896cf69676b` submodule commit). Do **not** modify `Q5_K` math without proof.
2. **For a standalone hardening PR (on a machine with CMake + working C++ compiler):**
   - Route `qwen35/gguf_target_loader.cpp:1000-1031`, `moe_expert_compute_ipc.cpp:608-610`, `laguna_backend.cpp:3120-3122`, and `mmproj_file.cpp:52-58` through `luce::common::gguf_tensor_in_file()`.
   - Fix `gguf_mmap.h:213` to `if (length > size_ - offset) length = size_ - offset;`.
   - Free `meta_ctx` on early error returns at `qwen35/gguf_target_loader.cpp:498-578` (e.g., via a local RAII guard or `cleanup` lambda).
   - Add regression tests covering `metadata_only` truncation (POSIX + Windows) and overflowed offsets, then run `test_server_unit`.

---

## 15. Final Contribution Readiness Review

| Criterion | Status | Evidence |
| :--- | :--- | :--- |
| Root cause identified | **No** | Stride hypothesis disproved; old submodule `b896cf69676b` & original GGUF unavailable |
| Fix implemented | **No** | Zero C++ files modified |
| Regression test added | **No** | No C++ fix implemented (PR #459 already added `test_gguf_tensor_in_file_bounds` & `test_gguf_bounds_error_reports_operands`) |
| Existing tests pass | **Not run** | C++ toolchain unavailable (`g++.exe` DLL relocation error); Python math checks passed |
| Build succeeds | **Not run** | CMake / working C++ compiler unavailable |
| No unrelated changes | **Yes** | Only `docs/contributions/*.md` added |
| Documentation complete | **Yes** | Both investigation and final audit reports written |
| Upstream compatibility | **Yes** | Zero source edits |

### Final Verdict: **`ROOT CAUSE NOT CONFIRMED`**

You are **not** ready to open a PR claiming to fix Issue #318. You *are* ready to (a) comment on Issue #318 with the disproved stride math and request the new `gguf_bounds_error()` output from `main`, and/or (b) build the standalone bounds-check hardening PR described below once you have a working C++ build environment.

---

## 16. Suggested Pull Request (Only for the Independent Hardening Work)

- **Suggested Title:** `fix(gguf): reuse gguf_tensor_in_file() across metadata_only, MoE IPC, and Laguna loaders`
- **Scope:** Update `qwen35/gguf_target_loader.cpp` (`metadata_only`), `common/moe_expert_compute_ipc.cpp`, `laguna/laguna_backend.cpp`, `common/vision/mmproj_file.cpp`, and `common/gguf_mmap.h:213` — **do not claim this fixes #318** unless reproduced.
- **Testing required before opening PR:** Build cleanly and pass `test_server_unit` (plus a synthetic truncated-file test for `metadata_only`).

---

## 17. Beginner-Friendly Explanation

Think of this audit as a **second opinion from a senior engineer**:
1. We checked Git first — your branch is clean, synced with `upstream/main`, and completely safe.
2. We re-checked the `Q5_K` math from scratch — 256 weights fit in 176 bytes, so `[6144, 5120]` is definitely **`21,626,880` bytes**, leaving ~1.64 GB before the end of the file. The bug reporter's guess about broken SSM strides isn't supported by the code.
3. We verified that PR #459 added **safety and better error messages**, and PR #486 replaced an **older external `ggml` submodule** that we can't see on disk.
4. While auditing every loader in the repo, we caught real, small safety gaps in a few other spots (Windows skipping a check in `metadata_only`, two loaders still using wrap-prone `off + sz > file_size`, an allocation before bounds-checking, a minor leak on malformed metadata, and a wrap risk in `advise_willneed`).
5. **Why we didn't edit C++ code:** Never ship blind C++ edits you can't compile or test—and never claim to fix a bug (#318) you haven't reproduced!
