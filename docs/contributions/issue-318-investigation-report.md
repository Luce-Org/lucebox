# Lucebox Issue #318 Investigation Report (Revised)

- **Repository:** `https://github.com/Luce-Org/lucebox` (fork: `https://github.com/Pranshu10khtk/lucebox`)
- **Local clone path:** `luncbox/` (branch: `investigate/gguf-loader-318`, clean working tree before report)
- **Current `HEAD` inspected:** `0f96f59468a5ab52ddc8847cfe11d4becc478218` (`main == origin/main == upstream/main`, 0 ahead / 0 behind)
- **Original reported commit:** `c95dfca` (`c95dfcab4169dbbac8c4ffe6889823e2f1ddc03f`, May 30, 2026)
- **Related issue:** `https://github.com/Luce-Org/lucebox/issues/318`
- **Related PRs:**
  - PR **#459** (`cbaf548687434d88fc8203e2951a33f46bfaa049`, merged Jun 29, 2026)
  - PR **#486** (`ad69d12d6e922a3e3ccf2ad97c9975d62a107f83`, merged Jul 8, 2026)

---

## Executive Summary

The original Issue #318 report suspected that `gguf_get_tensor_size()` called `ggml_nbytes()` on `meta_ctx` with broken `nb[]` strides for SSM tensors. **Inspection of the actual code disproves that hypothesis:**

1. `gguf_get_tensor_size()` reads `ctx->info[tensor_id].t`, **not** `meta_ctx`.
2. `gguf.cpp` computes `nb[]` identically for every tensor—it has no SSM-specific stride logic.
3. For `blk.56.ssm_out.weight` (`Q5_K`, `[6144, 5120]`), `ggml_nbytes()` computes exactly **`21,626,880` bytes**, matching Python `gguf` v0.19.0 with **0 bytes** of discrepancy.
4. At `c95dfca`, `server/deps/llama.cpp` was an external git submodule (`b896cf69676b0669b8cee3db67e311052064175e`, not cached locally). PR #459 added overflow safety and diagnostics (`gguf_bounds_error()`), and PR #486 vendorized a newer `ggml` snapshot (`6fbe72d67069136bbd370be703e1d4f441b5e942` + PR `#35`).
5. **No C++ source files were modified.** Reproducing or disproving the exact runtime failure requires either running current `main` on the original 16.82 GB model file (to capture PR #459's four-operand diagnostic output) or inspecting the uncached old submodule commit `b896cf69676b0669b8cee3db67e311052064175e`.

---

## 1. Why the Original Stride Hypothesis Is Disproved

The Issue #318 report stated:
> `gguf_get_tensor_size()` calls `ggml_nbytes()` on the tensor in the meta context... This suggests the strides (`nb[]`) are being set incorrectly for SSM tensors in the meta context created by `gguf_init_from_file`.

Actual source inspection proves three contradictions in that claim:

1. **Wrong struct referenced:**  
   `server/deps/llama.cpp/ggml/src/gguf.cpp:1173-1176`:
   ```cpp
   size_t gguf_get_tensor_size(const struct gguf_context * ctx, int64_t tensor_id) {
       GGML_ASSERT(tensor_id >= 0 && tensor_id < gguf_get_n_tensors(ctx));
       return ggml_nbytes(&ctx->info[tensor_id].t);
   }
   ```
   `gguf_get_tensor_size()` uses `ctx->info[tensor_id].t` inside `gguf_context`, **not** the `ggml_tensor` inside `meta_ctx`.

2. **No SSM-specific stride calculation exists:**  
   `server/deps/llama.cpp/ggml/src/gguf.cpp:801-806` runs the same loop for every tensor regardless of name or layer type:
   ```cpp
   info.t.nb[0] = type_size;
   info.t.nb[1] = info.t.nb[0]*(info.t.ne[0]/blck_size);
   for (int j = 2; j < GGML_MAX_DIMS; ++j) {
       info.t.nb[j] = info.t.nb[j - 1]*info.t.ne[j - 1];
   }
   ```

3. **No discrepancy with Python `gguf`:**  
   `ggml_nbytes()` produces **`21,626,880` bytes**, matching the reported Python `gguf` v0.19.0 value exactly.

**Also note from the reported server log:**  
`[loader] eos_id=248046 eos_chat_id=-1` appeared after `backend creation failed` because `stdout` (`std::printf`) was buffered while `stderr` (`std::fprintf`) was unbuffered. That proves execution passed steps 1–3 (`ggml_backend_alloc_buffer` succeeded) and failed inside step 4 at `c95dfca:server/src/qwen35/gguf_target_loader.cpp:649-652`:
```cpp
const size_t off = data_start + gguf_get_tensor_offset(gctx, tid);
const size_t sz  = gguf_get_tensor_size(gctx, tid);
if (off + sz > mm.len) {
    set_last_error(std::string("tensor '") + tname + "' overflows file");
```

---

## 2. Exact `Q5_K` Size Calculation

Tensor: `blk.56.ssm_out.weight`, type `GGML_TYPE_Q5_K`, shape `[6144, 5120]` (`ne = [6144, 5120, 1, 1]`).

Source definitions:
- `server/deps/llama.cpp/ggml/src/ggml-common.h:89-90`: `QK_K = 256`, `K_SCALE_SIZE = 12`
- `server/deps/llama.cpp/ggml/src/ggml-common.h:379-390`: `block_q5_K` with compile-time `static_assert`:
  - `2 * sizeof(ggml_half)` (`d`, `dmin`) = `4` bytes
  - `scales[K_SCALE_SIZE]` = `12` bytes
  - `qh[QK_K / 8]` = `32` bytes
  - `qs[QK_K / 2]` = `128` bytes
  - Total `sizeof(block_q5_K)` = **`176` bytes** per 256 elements
- `server/deps/llama.cpp/ggml/src/ggml.c:920-926`: `type_traits[GGML_TYPE_Q5_K]` sets `.blck_size = QK_K` (`256`) and `.type_size = sizeof(block_q5_K)` (`176`).

Stride calculation (`gguf.cpp:801-806`):
- `nb[0] = 176`
- `nb[1] = 176 * (6144 / 256) = 176 * 24 = 4,224`
- `nb[2] = 4,224 * 5,120 = 21,626,880`
- `nb[3] = 21,626,880 * 1 = 21,626,880`

`ggml_nbytes()` calculation (`server/deps/llama.cpp/ggml/src/ggml.c:1485-1508`):
```text
ggml_nbytes() = (6144 * 176 / 256) + (5120 - 1) * 4224 + (1 - 1) * 21626880 + (1 - 1) * 21626880
              = 4,224 + 21,622,656
              = 21,626,880 bytes
```

Comparison with reported file bounds:
- Reported offset: `15,038,670,688` (`0x38054F6E0`, 32-byte aligned, > 4 GiB)
- Expected size: `21,626,880` (32-byte aligned)
- Expected end: `15,060,297,568`
- Reported file size: `16,817,244,384` (`0x3EA5D8AE0`)
- Margin to EOF: **`1,756,946,816` bytes (~1.64 GiB)**

Because `size_t` and `off_t` are 64-bit on Ubuntu ARM64 (`LP64`), a 32-bit truncation is ruled out for the offset/size check (a 32-bit cap would hit around 4 GiB, far earlier than 15.04 GB).

---

## 3. Historical Submodule Investigation (`c95dfca`)

At the original reported commit **`c95dfca`** (May 30, 2026):
- `.gitmodules` configured:
  - `url = https://github.com/Luce-Org/llama.cpp-dflash-ggml.git`
  - `branch = luce-dflash`
  - `path = server/deps/llama.cpp`
- `git ls-tree c95dfca server/deps/` records:
  - `160000 commit b896cf69676b0669b8cee3db67e311052064175e  server/deps/llama.cpp`
  - `160000 commit 49d6c39e4dc0303442cda3bb758b3925d4399c49  server/deps/Block-Sparse-Attention`
- **Local availability:** `.git/modules` is empty in this clone, and `git show c95dfca:server/deps/llama.cpp` returns `fatal: bad object`. Therefore, **we cannot inspect or diff `b896cf69676b0669b8cee3db67e311052064175e` offline.**

Current vendored provenance (`server/deps/llama.cpp/VENDOR.md`, added by PR #486):
- Source repository: `https://github.com/Luce-Org/lucebox-ggml`
- Source base branch: `luce-dflash`
- Source base commit: `6fbe72d67069136bbd370be703e1d4f441b5e942`
- Included cherry-picked PR: `#35` (`0fe65d9354b7c5da52a7741d2e37ba85f0d0c925`)

**Changes to `gguf.cpp` between PR #486 (`ad69d12d`) and `HEAD` (`0f96f594`):**  
`git diff ad69d12d..HEAD -- server/deps/llama.cpp/ggml/src/gguf.cpp` shows only:
- 64 KiB buffered reading inside `gguf_reader` (`kBufSize`, `logical_pos`, `tell()`, `align_to()`).
- `std::unordered_map` duplicate-key and duplicate-tensor checks (replacing O(n²) loops).
- Empty-key rejection and `general.alignment` `GGUF_TYPE_UINT32` type check.
- Dimension check tightened from `ne[j] < 0` to `ne[j] <= 0`.
- **No changes** to `nb[]`, `ggml_nbytes()`, `gguf_get_data_offset()`, `gguf_get_tensor_offset()`, `gguf_get_tensor_size()`, or `block_q5_K`.

---

## 4. PR #459 and PR #486 Analysis

### PR #459 (`cbaf5486`, Jun 29, 2026)
- **Title:** `fix(gguf): overflow-safe diagnostic tensor bounds check across loaders (#459)`
- **Changed files:**
  - `server/src/common/gguf_bounds.h` *(new)*
  - `server/src/draft/draft_gguf_loader.cpp`
  - `server/src/laguna/laguna_target_loader.cpp`
  - `server/src/qwen35/gguf_target_loader.cpp`
  - `server/test/test_server_unit.cpp` *(now `server/test/unit/test_server_unit.cpp`)*
- **What it fixed:**
  - Replaced naive `off + sz > mm.len` (which wraps around `size_t` on malformed metadata and caused crashes in Issue #438) with subtraction-based `gguf_tensor_in_file()`.
  - Replaced opaque `"overflows file"` with `gguf_bounds_error()` printing `data_off`, `tensor_off`, `size`, `end`, `file_size`, tensor name, and type (making future occurrences of Issue #318 diagnosable).
  - Deduplicated hand-rolled `Mmap` structs onto `common/gguf_mmap.h`.
- **What it did NOT fix:** It did not modify `ggml_nbytes()`, `gguf_get_tensor_size()`, `gguf_get_tensor_offset()`, `gguf_get_data_offset()`, or GGUF parsing math.

### PR #486 (`ad69d12d`, Jul 8, 2026)
- **Title:** `vendorize llama.cpp ggml-only (#486)`
- Removed `.gitmodules` and vendorized the `ggml` subset from `Luce-Org/lucebox-ggml@6fbe72d67069136bbd370be703e1d4f441b5e942` + PR `#35`.
- Because `c95dfca`'s submodule commit (`b896cf69676b...`) is not locally cached, we cannot confirm whether PR #486 incidentally resolved an older `ggml`/`gguf.cpp` bug—only that the current vendorized `ggml` code does not exhibit a `Q5_K` stride/size defect.

Both PR #459 and PR #486 are ancestors of current `main` / `HEAD` (`0f96f594`).

---

## 5. Four-Operand Bounds-Check Investigation

Current implementation in `server/src/common/gguf_bounds.h:32-69`:

```cpp
inline bool gguf_tensor_in_file(size_t data_off, size_t tensor_off,
                                size_t tensor_sz, size_t file_size) {
    if (data_off > file_size) return false;
    const size_t data_avail = file_size - data_off;   // bytes from data section start to EOF
    if (tensor_off > data_avail) return false;
    return tensor_sz <= data_avail - tensor_off;
}
```

And `gguf_bounds_error()` (lines 44–69) checks `data_off <= SIZE_MAX - tensor_off && data_off + tensor_off <= SIZE_MAX - tensor_sz` before printing `end = data_off + tensor_off + tensor_sz` (or `"overflow"`).

### How each operand is obtained in `qwen35/gguf_target_loader.cpp`

| Operand | Source call | Underlying origin | Could it cause failure at `blk.56.ssm_out.weight`? |
| :--- | :--- | :--- | :--- |
| **`data_off`** | `gguf_get_data_offset(gctx)` (`gguf_target_loader.cpp:998`) | `ctx->offset = static_cast<size_t>(gr.tell())` after `gr.align_to(ctx->alignment)` (`gguf.cpp:818-825`) | Only if `data_off` was **> +1.76 GB** too large (would silently shift and corrupt earlier tensors before failing at `blk.56`). |
| **`tensor_off`** | `gguf_get_tensor_offset(gctx, tid)` (`gguf_target_loader.cpp:1071`) | `ctx->info[tid].offset` read from the tensor table and checked against running `ctx->size` (`gguf.cpp:810,832`) | Only if `gguf.cpp` accepted a corrupted offset or an earlier tensor had a massively inflated `padded_size`. |
| **`size`** | `gguf_get_tensor_size(gctx, tid)` (`gguf_target_loader.cpp:1073`) | `ggml_nbytes(&ctx->info[tid].t)` (`gguf.cpp:1173-1176`, `ggml.c:1485-1508`) | Only if the old submodule `b896cf69676b` returned **> 1.76 GB** for this tensor (current vendored code returns exact `21,626,880`). |
| **`file_size`** | `mm.size()` (`gguf_target_loader.cpp:1062`) | `query_file_identity_handle(fd, id)` → `static_cast<size_t>(id.size)` (`gguf_mmap.h:191-196`; at `c95dfca`: `fstat(fd, &st)` → `(size_t)st.st_size`) | Only if the binary opened a smaller/truncated/different file than the Python script checked. |

*(Note on `gguf.cpp` alignment & offset validation: `gguf_init_from_file_ptr()` at lines 830–841 requires every tensor's `ti.offset` to equal the running `ctx->size`, where each tensor advances `ctx->size` by `GGML_PAD(ggml_nbytes(&ti.t), ctx->alignment)`. It does **not** check `ctx->offset + ctx->size <= file_size` when `params.no_alloc == true`, which is why loaders must run `gguf_tensor_in_file()`.)*

---

## 6. 850 vs 851 Tensor Comparison

- **What is known (fact):** Issue #259 reported Qwen3.6-27B Q4_K_M loading with **850 tensors** on a V100, while Issue #318 reported `unsloth/Qwen3.6-27B-GGUF` (`Qwen3.6-27B-Q4_K_M.gguf`) having **851 tensors**.
- **What is NOT known (missing artifact):** We do not have either GGUF file locally to diff the exact tensor names, shapes, types, or `general.alignment` metadata key.
- **Could 1 extra tensor shift offsets enough to cause the reported overflow?**
  - **Normal alignment/header shift:** No. Adding one tensor info entry (e.g., a 17-char name like `rope_freqs.weight`, 1D F32) adds `8 + 17 + 4 + 8 + 4 + 8 = 49` bytes to the tensor table, shifting aligned `data_off` by at most **64 bytes** (or ~576 bytes including a 512-byte tensor payload). Even a 1 MiB extra tensor is **1,675× smaller** than the `1,756,946,816`-byte margin before EOF.
  - **Alignment / spec compliance:** Python `GGUFReader` already verified that the last tensor (`blk.63.post_attention_norm.weight`) ends at `16,817,244,384` = exact file size with **0 bytes gap**. So the extra tensor itself does **not** push `blk.56.ssm_out.weight` past EOF on a compliant reader.
  - **Possible indirect effect (hypothesis):** An extra tensor of an unexpected type, non-power-of-2/custom `general.alignment`, or unexpected ordering *could* trigger a bug in the old `b896cf69676b` submodule or mismatch an assumption in the loader—which can only be confirmed by inspecting the actual file and/or old submodule.

---

## 7. Remaining Evidence Needed to Reproduce Issue #318

Because the math in current `main` cannot produce the failure on the reported numbers, **yes—the exact original 851-tensor `Qwen3.6-27B-Q4_K_M.gguf` file (or its full header dump + a run on current `main`) is required to reproduce and pinpoint Issue #318.**

Specifically needed:
1. **Run current `main` (`0f96f594`)** against that exact `Qwen3.6-27B-Q4_K_M.gguf` file and capture either a successful load or the full `gguf_bounds_error()` message (`data_off`, `tensor_off`, `size`, `end`, `file_size`, `type`).
2. **Diff `gguf.cpp` / `ggml.c` / `ggml-common.h`** between the old submodule commit `Luce-Org/llama.cpp-dflash-ggml@b896cf69676b0669b8cee3db67e311052064175e` and the vendored snapshot `Luce-Org/lucebox-ggml@6fbe72d67069136bbd370be703e1d4f441b5e942`.
3. **Compare the tensor table** (names, types, shapes, offsets, `general.alignment`) of the 851-tensor unsloth file against the 850-tensor file from Issue #259.
4. **Verify file path/size parity** (`stat -c '%s'` on the exact path passed to `dflash_server` / `luce_server`) on the reporter's machine.

---

## 8. Potential Independent Code-Quality Improvements (Verified on `HEAD`)

All four ad-hoc bounds-check locations identified earlier **still exist** on `HEAD` (`0f96f594`):

| File & Lines | Current Behavior | Can safely migrate to `gguf_tensor_in_file()`? | Notes |
| :--- | :--- | :--- | :--- |
| `server/src/qwen35/gguf_target_loader.cpp:1000-1031` | In `plan.metadata_only`, computes `off = data_start + gguf_get_tensor_offset(...)`, checks `off < data_start \|\| off + sz < off`, and **wraps `off + sz > file_len` in `#if !defined(_WIN32)`** (completely skipping file-size validation on Windows!). Emits generic `"has invalid file range"`. | **Yes** | Move `GgufMmap mm; mm.open(...)` above the loop so `mm.size()` is available cross-platform, then validate with `gguf_tensor_in_file()` + `gguf_bounds_error()`. Note: already includes `common/gguf_bounds.h`. |
| `server/src/common/moe_expert_compute_ipc.cpp:608-610` | `const size_t off = data_start + gguf_get_tensor_offset(gctx, tid); const size_t sz = gguf_get_tensor_size(gctx, tid); if (off + sz > file_size) return {};` — **vulnerable to `size_t` overflow wraparound**. | **Yes** | Include `"common/gguf_bounds.h"`, keep `rel_off`, check `if (!gguf_tensor_in_file(data_start, rel_off, sz, file_size)) return {};`. No behavior change for valid files. |
| `server/src/laguna/laguna_backend.cpp:3120-3122` | Identical naive `size_t off = data_start + ...; if (off + sz > file_size) return {};` — **vulnerable to `size_t` overflow wraparound**. | **Yes** | Include `"common/gguf_bounds.h"`, replace with `gguf_tensor_in_file(data_start, rel_off, sz, file_size)`. Same return `{}` semantics. |
| `server/src/common/vision/mmproj_file.cpp:52-58` | Calls `staging.resize(size)` and `fseeko`/`fread` without checking bounds against file size first (detects truncation only *after* allocating `staging`). | **Yes (with file size query)** | Currently does not store `file_size` (`fopen` only). Adding a size query (e.g., `fseeko` to `SEEK_END` or `stat`) plus `gguf_tensor_in_file()` prevents oversized allocation on malformed metadata. |

**None of these four files were modified**, because:
- They are independent code-quality/hardening improvements, not confirmed fixes for Issue #318.
- This Windows environment currently has no working C++ compiler (`C:\MinGW\bin\g++.exe` fails with `{Illegal System DLL Relocation}`; no CMake/Ninja/MSVC/Clang installed), so edits cannot be compiled or regression-tested locally.

---

## 9. Confirmed Facts vs Hypotheses

### Confirmed Facts
- `gguf_get_tensor_size()` calls `ggml_nbytes(&ctx->info[tensor_id].t)`, not `meta_ctx` (`gguf.cpp:1173-1176`).
- `gguf.cpp` computes `nb[]` uniformly with no SSM-specific branch (`gguf.cpp:801-806`).
- `sizeof(block_q5_K) == 176`, `QK_K == 256`, and `ggml_nbytes()` for `Q5_K [6144, 5120]` equals **`21,626,880` bytes**.
- `15,038,670,688 + 21,626,880 = 15,060,297,568`, leaving **`1,756,946,816` bytes** before `16,817,244,384`.
- At `c95dfca`, `server/deps/llama.cpp` was submodule commit `b896cf69676b0669b8cee3db67e311052064175e`.
- PR #459 (`cbaf5486`) is merged in `main`; it improved overflow safety and diagnostics without changing tensor-size math.
- PR #486 (`ad69d12d`) is merged in `main`; it vendorized `lucebox-ggml@6fbe72d67069136bbd370be703e1d4f441b5e942` + PR `#35`.
- No commit after PR #486 changed `nb[]`, `ggml_nbytes()`, or `block_q5_K`.
- All four ad-hoc bounds-check locations listed in Section 8 exist on `HEAD` and are safe migration candidates.
- Python 3.13.5 verified the `Q5_K` math, EOF margin, and alignment-shift arithmetic; C++ unit tests (`server/test/unit/test_server_unit.cpp:22548-22608`) were **not** executed due to the broken/missing C++ toolchain.

### Hypotheses / Unverified Possibilities
- Whether `b896cf69676b0669b8cee3db67e311052064175e` had a bug in `gguf.cpp`, `ggml.c`, or `block_q5_K` (uncached locally).
- Whether the 851st tensor in `unsloth/Qwen3.6-27B-GGUF` triggers an edge case (e.g., unusual metadata/alignment/ordering) not seen in the 850-tensor file from Issue #259.
- Whether the reporter's runtime binary opened a different/truncated copy of the file than Python inspected.
- Whether Issue #318 still reproduces on current `main` (`0f96f594`).

---

## Final Verdict

**`MORE EVIDENCE REQUIRED`**

Reason: The original `Q5_K` stride-calculation hypothesis is disproved in the current vendored `ggml` code, PR #459 only improved overflow safety and diagnostics (not size math), and PR #486 replaced an uncached external submodule (`b896cf69676b0669b8cee3db67e311052064175e`). Without either running current `main` on the exact 851-tensor GGUF file (to read PR #459's `gguf_bounds_error()` output) or diffing `b896cf69676b0669b8cee3db67e311052064175e`, we cannot claim the original bug is fixed, reproduced, or caused by a specific historical `ggml` defect.

---

## Beginner-Friendly Explanation

Think of the original bug report like a detective clue where someone said: *"The shipping label says my box is too big for the truck, so the ruler used to measure boxes must be broken."*

When we checked the ruler (`ggml_nbytes()` for `Q5_K`), we found it is **exact**: 256 weights fit in 176 bytes, so `[6144, 5120]` really is **`21,626,880` bytes**—the exact same number Python got. Even adding one extra box (851 tensors instead of 850) only shifts the starting line by a few dozen bytes (not 1.76 gigabytes!).

So why did the old code at `c95dfca` complain? Because the old error message only yelled `"overflows file"` without printing the four numbers it compared (`data_off`, `tensor_off`, `size`, `file_size`). Meanwhile, the engine also switched from an older external `ggml` copy (`b896cf69676b`, which we don't have on disk) to a newer built-in copy (PR #486), and added a much clearer, safer checker (PR #459).

To solve the mystery for good, we need to run the **new** checker on the **same** 851-tensor file—or inspect that old `b896cf69676b` code—so we can see which of the four numbers actually disagreed. Along the way, we also spotted 4 other spots in the repo still using the old, unsafe checker that would make a great, clean follow-up PR once you have a working C++ compiler.
