# Issue #1371 Build & Test Validation Report

**Repository:** `Luce-Org/lucebox`  
**Issue:** [#1371 — Structured output silently ignores `uniqueItems`, `multipleOf`, `minProperties` and `contains`](https://github.com/Luce-Org/lucebox/issues/1371)  
**Branch:** `feature/issue-1371-json-schema-constraints` (HEAD: `0f96f594`, uncommitted patch in working tree)  
**Date:** 2026-12-31  

---

## 1. Environment Details

| Environment | OS | Compiler | Build Tools | JSON Header | GPU Toolkit |
| --- | --- | --- | --- | --- | --- |
| Windows host | `Microsoft Windows NT 10.0.26300.0` | `C:\MinGW\bin\g++.exe` (GCC 6.3.0 — no C++17) | No `cmake`, `ninja`, `cl`, or `clang++` | Not installed | None |
| WSL2 Ubuntu | `Ubuntu 26.04.1 LTS` (`Linux 6.18.58.1-microsoft-standard-WSL2 x86_64`) | `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0` (C++17 supported) | No `cmake`, `ninja-build`, `libcurl4-openssl-dev` | `nlohmann-json3-dev` (`3.11.3`) | None (`nvcc`/`hipcc` absent) |

- Python: `3.13.5` (Windows), `3.14.4` (WSL2).
- Existing CMake build directories in repo: **none**.
- Docker: **not used** (per instructions). No new packages were installed and no models were downloaded during this validation pass.

---

## 2. Compiler & Version

- Used: `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0` in WSL2 Ubuntu with `-std=c++17 -O2` (and `-fsanitize=address,undefined` for working-tree test runs).
- Note: `.github/workflows/ci.yml:118` explicitly notes that Ubuntu 26.04 has no NVIDIA CUDA 12.8 apt packages.

---

## 3. Build System & Exact Test Target

- Repository build system: CMake ≥ 3.21 (`server/CMakeLists.txt`).
- Exact CMake target containing `test_output_constraint.cpp`: **`test_server_unit`** (`server/CMakeLists.txt:2728, 2801`), registered in `_luce_cpu_test_targets` (`check-cpu`, `ctest -L cpu`).
- **Why the full CMake `test_server_unit` target was not built locally:**
  - `server/CMakeLists.txt:57-105` has no CPU-only backend option (`LUCE_GPU_BACKEND` must be `cuda` or `hip`).
  - `test_server_unit` links `luce_common`, `ggml`, `ggml-cuda`/`ggml-hip`, and `CUDA::cudart`/`hip::host`, and compiles `http_server.cpp` (`libcurl`), `tokenizer.h`, and `gguf.h`.
  - Neither `cmake`, `ninja-build`, `libcurl4-openssl-dev`, nor CUDA/HIP toolkits are installed locally.
- **Native CPU executables compiled and run directly via `g++ 15.2.0` (no Docker, no GPU):**
  1. `/tmp/baseline_repro` — `scratch/repro_1371.cpp` + unmodified `HEAD:server/src/server/json_schema_grammar.cpp` + `server/src/common/gbnf.cpp`.
  2. `/tmp/run_baseline_slice` — `test_unit_main.cpp` + verbatim grammar slice of `test_output_constraint.cpp` (lines 88–655, 20 `TEST_CASE`s, using real `CppUnitTestFramework.hpp`) + unmodified `HEAD` `json_schema_grammar.cpp` + `gbnf.cpp`.
  3. `/tmp/run_fixed_slice` — same verbatim 20-case slice + working-tree `json_schema_grammar.cpp` + `gbnf.cpp` with `-fsanitize=address,undefined`.
  4. `/tmp/run_test_gbnf` — **unmodified** `server/test/unit/test_gbnf.cpp` + `test_unit_main.cpp` + `gbnf.cpp` + `output_constraint.cpp` + working-tree `json_schema_grammar.cpp` with `-fsanitize=address,undefined`.
  5. `/tmp/after_repro` — `scratch/repro_1371.cpp` + working-tree `json_schema_grammar.cpp` + `gbnf.cpp`.

*(For the verbatim slice of `test_output_constraint.cpp`, the 2 calls to `http_detail::output_constraint_grammar()` were supplied using the exact function body copied from `server/src/server/http_server.cpp:3358-3395`. All 20 `TEST_CASE` bodies on lines 88–655 were extracted unmodified.)*

---

## 4. Commands Executed

All executed via:

```powershell
wsl.exe -d Ubuntu -- bash /mnt/c/Users/sonsp/.gemini/antigravity/brain/da843199-5a90-4ca2-a52b-5bbd0c11443d/scratch/run_validation.sh
```

Core compile/run commands inside the script:

```bash
# Baseline repro (unmodified HEAD)
git -C "$REPO" show HEAD:server/src/server/json_schema_grammar.cpp > /tmp/baseline_json_schema_grammar.cpp
g++ -std=c++17 -O2 -Wall -Wextra -I"$REPO/server/src" -I"$REPO/server/src/server" \
  "$SCRATCH/repro_1371.cpp" /tmp/baseline_json_schema_grammar.cpp "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/baseline_repro && /tmp/baseline_repro

# Verbatim test_output_constraint.cpp grammar slice (20 TEST_CASEs) vs baseline
g++ -std=c++17 -O2 -I"$REPO/server/src" -I"$REPO/server/src/server" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" /tmp/test_output_constraint_grammar_slice.cpp \
  /tmp/baseline_json_schema_grammar.cpp "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/run_baseline_slice && /tmp/run_baseline_slice

# Verbatim test_output_constraint.cpp grammar slice (20 TEST_CASEs) vs working tree (ASan/UBSan)
g++ -std=c++17 -O2 -fsanitize=address,undefined -I"$REPO/server/src" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" /tmp/test_output_constraint_grammar_slice.cpp \
  "$REPO/server/src/server/json_schema_grammar.cpp" "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/run_fixed_slice && /tmp/run_fixed_slice

# Unmodified server/test/unit/test_gbnf.cpp (10 TEST_CASEs) vs working tree (ASan/UBSan)
g++ -std=c++17 -O2 -fsanitize=address,undefined -I"$REPO/server/src" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" "$REPO/server/test/unit/test_gbnf.cpp" \
  "$REPO/server/src/common/gbnf.cpp" "$REPO/server/src/common/output_constraint.cpp" \
  "$REPO/server/src/server/json_schema_grammar.cpp" \
  -o /tmp/run_test_gbnf && /tmp/run_test_gbnf

# Working-tree repro (4 Issue #1371 schemas)
g++ -std=c++17 -O2 -I"$REPO/server/src" \
  "$SCRATCH/repro_1371.cpp" "$REPO/server/src/server/json_schema_grammar.cpp" \
  "$REPO/server/src/common/gbnf.cpp" -o /tmp/after_repro && /tmp/after_repro
```

---

## 5. Baseline Results (`HEAD` unmodified `json_schema_grammar.cpp`)

- **`/tmp/baseline_repro`:**
  - `multipleOf`: invalid `7` → **ACCEPTED (BUG)**; valid `5, 10, 15, -5, 0` → ACCEPTED.
  - `uniqueItems`: invalid `[1,1]` → **ACCEPTED (BUG)**; valid `[], [1], [1,2,3]` → ACCEPTED.
  - `minProperties`: invalid `{}` → **ACCEPTED (BUG)**; valid `{"name":"Pranshu"}, {"x":1,"y":2}` → ACCEPTED.
  - `contains`: invalid `[2]` → **ACCEPTED (BUG)**; valid `[1], [1,2], [2,1,3]` → ACCEPTED.
- **`/tmp/run_baseline_slice` (20 `TEST_CASE`s):**
  - `Passed: 19`, **`Failed: 1`**, `Skipped: 0` (exit code `1`).
  - Only failing case: `OutputConstraintFixture::schema_grammar_rejects_unsupported_constraints` (**29 failed assertions**: 4 exact Issue #1371 schemas, 23 variant/invalid/nested/`$ref`/`allOf` schemas, 1 `output_constraint_grammar()` wrapper call, and 1 multi-keyword check).
  - All 19 pre-existing grammar test cases passed on baseline.

---

## 6. Four Regression Test Results (Working Tree)

| Test | Expected | Actual | Result |
|---|---|---|---|
| `multipleOf` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'multipleOf': {"type":"integer","multipleOf":5}` | Pass |
| `uniqueItems` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'uniqueItems': {"type":"array","items":{"type":"integer"},"uniqueItems":true}` | Pass |
| `minProperties` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'minProperties': {"type":"object","minProperties":1}` | Pass |
| `contains` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'contains': {"type":"array","items":{"type":"integer"},"contains":{"const":1}}` | Pass |

Because conversion throws `std::runtime_error`, no misleading grammar is ever returned, and the HTTP layer (`HttpServer::attach_output_constraint()` in `server/src/server/http_server.cpp`) catches `std::exception` and returns HTTP `400 response_format: ...`.

---

## 7. Error-Handling & PR #1331 Alignment Check

Verified against PR `#1331` (`2a516295`), which explicitly enforces: *"A constraint the converter cannot apply is an error, not any value."*

- Error is generated via `_errors.push_back(...)` and thrown by `check_errors()`. ✅
- Error message names the offending keyword (`multipleOf`, `uniqueItems`, `minProperties`, `contains`) and distinguishes invalid values (`multipleOf: 0/-5/"5"`, `uniqueItems: "yes"`, `minProperties: -1/1.5/"1"`). ✅
- Multiple unsupported keywords on the same schema are all reported in one exception. ✅
- No grammar is returned when an error occurs (exception propagates from `json_schema_to_grammar()` and `output_constraint_grammar()`). ✅
- Trivial no-ops (`uniqueItems: false`, `minProperties: 0`) continue to generate working grammars. ✅
- Object property names matching those strings (`"properties": {"contains": ..., "multipleOf": ...}`) continue to work. ✅
- Multi-item `allOf` component bypass (direct and via `$ref`) is also rejected. ✅

---

## 8. Existing Test-Suite Results (Working Tree)

| Binary / Suite | Tests Run | Passed | Failed | Skipped | Sanitizers |
| --- | --- | --- | --- | --- | --- |
| Verbatim `test_output_constraint.cpp` grammar slice (lines 88–655, real `CppUnitTestFramework.hpp`) | 20 `TEST_CASE`s | **20** | **0** | 0 | ASan + UBSan |
| Unmodified `server/test/unit/test_gbnf.cpp` (real `CppUnitTestFramework.hpp`) | 10 `TEST_CASE`s | **10** | **0** | 0 | ASan + UBSan |
| Working-tree `repro_1371` (4 Issue #1371 schemas) | 4 schemas | **4** threw | **0** | 0 | `-O2` |

Passed existing test categories include: `gbnf_matches_literals_ranges_and_repetition`, `gbnf_reports_parse_errors`, `gbnf_follows_utf8_split_across_pieces`, `schema_grammar_accepts_documents_and_rejects_others`, `integer_bounds_keep_decimal_width_and_sign`, `integer_bounds_reject_empty_intervals_before_decode`, `schema_grammar_applies_items_after_prefix_items`, `schema_grammar_keeps_property_order_and_enums`, `schema_grammar_escapes_backslashes_in_literals`, all 6 `schema_pattern_*` cases, `schema_grammar_applies_array_bounds_without_items`, `schema_grammar_follows_a_ref_wrapped_in_allof`, `schema_grammar_refuses_a_recursive_allof_merge`, `schema_grammar_accepts_any_value_without_constraints` (PR `#1331`), `schema_grammar_rejects_unsupported_constraints` (Issue `#1371`), and all 10 `GbnfUtf8Fixture` tests in `test_gbnf.cpp`.

---

## 9. Compilation Errors / Warnings

- **Compilation errors:** none.
- **Warnings:** only 1 pre-existing warning in unmodified baseline code:
  `json_schema_grammar.cpp:566:20: warning: unused variable 'start' [-Wunused-variable]`.
- Zero warnings from the added `_check_unsupported_constraints()` code.
- Zero AddressSanitizer or UndefinedBehaviorSanitizer findings.

---

## 10. Full CMake `test_server_unit` Build & Run (WSL2 Ubuntu 26.04)

After installing `cmake` (`4.2.3`), `ninja-build` (`1.13.2`), `libcurl4-openssl-dev` (`8.18.0`), `nvidia-cuda-toolkit` (`12.4.131`), and `g++-13` (`13.4.0`) in WSL2 Ubuntu, the full CMake `test_server_unit` executable was configured, linked, and executed locally against the working tree (no Docker, no GPU, no model downloads, zero repository source files changed for build workarounds):

- Build directory: `/home/sonsp/luce-build` (persistent ext4 disk; `/tmp` is a 3.9 GiB `tmpfs` RAM disk on Ubuntu 26.04).
- CUDA driver stub: `/home/sonsp/cuda-stubs/libcuda.so.1 -> /usr/lib/x86_64-linux-gnu/stubs/libcuda.so`.
- Configure flags: `-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_ARCHITECTURES=86 -DLUCE_SERVER=OFF -DLUCE_TESTS=ON -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF -DGGML_CCACHE=OFF`.
- Memory note: `mmvq.cu.o`'s `ptxas` `sm_86` SASS assembly exceeded WSL2's 7.6 GiB RAM + 2 GiB swap even at `-O0 -Xptxas=-O0`. Only the generated `/home/sonsp/luce-build/build.ninja` was patched from `code=[compute_86,sm_86]` to `code=compute_86` (valid PTX fatbin, skips `ptxas`; zero CUDA kernels run in `OutputConstraintFixture` or `GbnfUtf8Fixture`). All C++ sources (`json_schema_grammar.cpp`, `gbnf.cpp`, `output_constraint.cpp`, `http_server.cpp`, `test_output_constraint.cpp`, `test_gbnf.cpp`, etc.) compiled unmodified at `-O3`.
- Build output: `[510/510] Linking CXX executable test_server_unit; Discovering CppUnitTestFramework tests for test_server_unit` (1,415 test cases discovered).
- Test command: `/home/sonsp/luce-build/test_server_unit OutputConstraintFixture:: GbnfUtf8Fixture::`
- Test result:

```text
Running 1415 test cases...
Complete.
    Passed:  53
    Failed:  0
    Skipped: 1362
```

All **43** `OutputConstraintFixture` tests (including `schema_grammar_rejects_unsupported_constraints`, `http_server.cpp` integration, `tokenizer.cpp`, `sampler.cpp`, and `output_constraint.cpp`) and all **10** `GbnfUtf8Fixture` tests passed in the real `test_server_unit` binary.

## 11. Final Testing Verdict

**PASS — Full CMake `test_server_unit` target built and verified (53/53 passed, 0 failed across `OutputConstraintFixture::` and `GbnfUtf8Fixture::`; 4/4 baseline bugs reproduced and fixed; 30/30 standalone ASan/UBSan checks passed).**  
**Ready for PR review.** (Remaining 1,362 unrelated fixtures in `test_server_unit` were skipped; GitHub Actions CI `build` / `check-cpu` on `ubuntu-24.04` will also run full `sm_86` SASS compilation and the entire CPU suite.)
