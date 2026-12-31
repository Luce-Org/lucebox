# Issue #1371 Build & Test Validation Report

**Repository:** `Luce-Org/lucebox`  
**Issue:** [#1371 — Structured output silently ignores `uniqueItems`, `multipleOf`, `minProperties` and `contains`](https://github.com/Luce-Org/lucebox/issues/1371)  
**Branch:** `feature/issue-1371-json-schema-constraints` (original patch committed on `0f96f594` as `c5cdb280`, then merged `main` at `ddad589d`, plus post-review fixes in the working tree)
**Date:** 2026-12-31  

---

## 1. Validation Timeline & Environments

This validation ran in **three distinct passes** (no Docker, no GPU, no model downloads):

1. **Pass 1 — Initial standalone CPU validation (pre-CMake, before installing build/CUDA packages):**
   - Compiled `json_schema_grammar.cpp`, `gbnf.cpp`, and `output_constraint.cpp` directly with `g++ 15.2.0` and `nlohmann-json3-dev` (`3.11.3`) in WSL2 Ubuntu 26.04.
   - At that time, `cmake`, `ninja-build`, `libcurl4-openssl-dev`, and `nvidia-cuda-toolkit` were not yet installed.
2. **Pass 2 — Full CMake `test_server_unit` build (after installing packages in WSL2 Ubuntu 26.04):**
   - Installed `cmake` (`4.2.3`), `ninja-build` (`1.13.2`), `libcurl4-openssl-dev` (`8.18.0`), `nvidia-cuda-toolkit` (`12.4.131`), and `g++-13` (`13.4.0`).
   - Built and ran `test_server_unit` (`OutputConstraintFixture:: GbnfUtf8Fixture::`) against `c5cdb280`'s patch (before merging `main`).
3. **Pass 3 — Post-review C++ fixes and re-verification (after merging `main` at `ddad589d`):**
   - Fixed `minProperties: 0.0` / `-0.0` handling and hoisted `_check_unsupported_constraints()` above `$ref` inside `allOf`'s `add_component()`.
   - Rebuilt `test_server_unit` incrementally and re-ran `OutputConstraintFixture:: GbnfUtf8Fixture::`, `test_gbnf.cpp` (ASan/UBSan), and targeted ASan/UBSan checks for the review fixes.

| Environment | OS | Compiler | Build Tools | JSON Header | GPU Toolkit |
| --- | --- | --- | --- | --- | --- |
| Windows host | `Microsoft Windows NT 10.0.26300.0` | MinGW GCC 6.3.0 (no C++17) | None | Not installed | None |
| WSL2 Ubuntu (Pass 1) | `Ubuntu 26.04.1 LTS` (`x86_64`) | `g++ 15.2.0` (C++17) | Not yet installed | `nlohmann-json3-dev` (`3.11.3`) | Not yet installed |
| WSL2 Ubuntu (Passes 2–3) | `Ubuntu 26.04.1 LTS` (`x86_64`) | `g++ 15.2.0`, `g++-13 13.4.0` | `cmake 4.2.3`, `ninja 1.13.2`, `libcurl4-openssl-dev 8.18.0` | `nlohmann-json3-dev` (`3.11.3`) | `nvidia-cuda-toolkit 12.4.131` |

- Python: `3.13.5` (Windows), `3.14.4` (WSL2).
- Existing CMake build directories inside the repo: **none** (out-of-tree build kept in `<build-dir>` on ext4).
- Note: `.github/workflows/ci.yml:135` notes that `ubuntu-latest` (Ubuntu 26.04) has no NVIDIA CUDA 12.8 apt packages; Ubuntu 26.04's own multiverse repo provides CUDA `12.4.131` with `g++-13`.

---

## 2. Build System & Exact Test Target

- Repository build system: CMake ≥ 3.21 (`server/CMakeLists.txt`).
- Exact CMake target containing `test_output_constraint.cpp`: **`test_server_unit`** (`server/CMakeLists.txt:2728, 2801`), registered in `_luce_cpu_test_targets` (`check-cpu`, `ctest -L cpu`).
- `server/CMakeLists.txt:57-105` requires `LUCE_GPU_BACKEND` to be `cuda` or `hip` (no CPU-only backend option), and `test_server_unit` links `luce_common`, `ggml`, `ggml-cuda`/`ggml-hip`, and `CUDA::cudart`/`hip::host`.

---

## 3. Pass 1 — Initial Standalone CPU Validation (Pre-Install, on `0f96f594`)

Before installing CMake/CUDA, temporary local scripts outside the repository (`<scratch>/repro_1371.cpp` and `<scratch>/run_validation.sh`) compiled and ran:

1. **Baseline repro (`0f96f594` unmodified `json_schema_grammar.cpp` + `gbnf.cpp`):**
   - `multipleOf`: invalid `7` → **ACCEPTED (BUG)**; valid `5, 10, 15, -5, 0` → ACCEPTED.
   - `uniqueItems`: invalid `[1,1]` → **ACCEPTED (BUG)**; valid `[], [1], [1,2,3]` → ACCEPTED.
   - `minProperties`: invalid `{}` → **ACCEPTED (BUG)**; valid `{"name":"Pranshu"}, {"x":1,"y":2}` → ACCEPTED.
   - `contains`: invalid `[2]` → **ACCEPTED (BUG)**; valid `[1], [1,2], [2,1,3]` → ACCEPTED.
2. **Extracted grammar slice of `test_output_constraint.cpp` (at `c5cdb280`, lines 88–655, 20 `TEST_CASE`s):**
   - Compiled with `test_unit_main.cpp` and the real `CppUnitTestFramework.hpp`; the 2 calls to `http_detail::output_constraint_grammar()` were supplied from `server/src/server/http_server.cpp:3358-3395`.
   - *(After merging `main` at `ddad589d`, those 20 tests plus 4 merged tests from `#1344`/`#1359` occupy lines 90–947, with `schema_grammar_rejects_unsupported_constraints` starting at line 824.)*
   - vs. unmodified `0f96f594`: **19 passed, 1 failed, 0 skipped** (exit code `1`; only `schema_grammar_rejects_unsupported_constraints` failed, 29 assertions).
   - vs. `c5cdb280` patch (ASan + UBSan): **20 passed, 0 failed, 0 skipped**.
3. **Unmodified `server/test/unit/test_gbnf.cpp` (10 `TEST_CASE`s, ASan + UBSan):** **10 passed, 0 failed, 0 skipped**.
4. **Working-tree repro (4 Issue #1371 schemas):** all 4 threw `std::runtime_error` naming the offending keyword.

### Sanitized Standalone Commands (Pass 1)

```bash
# Baseline repro (unmodified 0f96f594)
git -C "$REPO" show 0f96f594:server/src/server/json_schema_grammar.cpp > /tmp/baseline_json_schema_grammar.cpp
g++ -std=c++17 -O2 -Wall -Wextra -I"$REPO/server/src" -I"$REPO/server/src/server" \
  "$SCRATCH/repro_1371.cpp" /tmp/baseline_json_schema_grammar.cpp "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/baseline_repro && /tmp/baseline_repro

# Unmodified server/test/unit/test_gbnf.cpp (10 TEST_CASEs, ASan/UBSan)
g++ -std=c++17 -O2 -fsanitize=address,undefined -I"$REPO/server/src" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" "$REPO/server/test/unit/test_gbnf.cpp" \
  "$REPO/server/src/common/gbnf.cpp" "$REPO/server/src/common/output_constraint.cpp" \
  "$REPO/server/src/server/json_schema_grammar.cpp" \
  -o /tmp/run_test_gbnf && /tmp/run_test_gbnf
```

---

## 4. Four Regression Test Results

| Test | Expected | Actual | Result |
|---|---|---|---|
| `multipleOf` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'multipleOf': {"type":"integer","multipleOf":5}` | Pass |
| `uniqueItems` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'uniqueItems': {"type":"array","items":{"type":"integer"},"uniqueItems":true}` | Pass |
| `minProperties` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'minProperties': {"type":"object","minProperties":1}` | Pass |
| `contains` | Reject or enforce correctly | Threw `std::runtime_error`: `JSON schema conversion failed:\nUnsupported JSON schema keyword 'contains': {"type":"array","items":{"type":"integer"},"contains":{"const":1}}` | Pass |

Because conversion throws `std::runtime_error`, no misleading grammar is ever returned, and `HttpServer::attach_output_constraint()` (`server/src/server/http_server.cpp:3557`) returns HTTP `400 response_format: ...`.

---

## 5. Pass 2 — Full CMake `test_server_unit` Build (on `c5cdb280`, pre-merge)

- Build directory: `<build-dir>` (persistent ext4 disk; `/tmp` is a 3.9 GiB `tmpfs` RAM disk on Ubuntu 26.04).
- CUDA driver stub: `<cuda-stubs>/libcuda.so.1 -> /usr/lib/x86_64-linux-gnu/stubs/libcuda.so`.
- Configure flags: `-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_ARCHITECTURES=86 -DLUCE_SERVER=OFF -DLUCE_TESTS=ON -DLUCE_ENABLE_BSA=OFF -DLUCE_FA_ALL_QUANTS=OFF -DGGML_CCACHE=OFF`.
- Memory note: `mmvq.cu.o`'s `ptxas` `sm_86` SASS assembly exceeded WSL2's 7.6 GiB RAM + 2 GiB swap even at `-O0 -Xptxas=-O0`. Only the generated `<build-dir>/build.ninja` was switched from `code=[compute_86,sm_86]` to `code=compute_86` (valid PTX fatbin, skips `ptxas`; zero CUDA kernels run in `OutputConstraintFixture` or `GbnfUtf8Fixture`). All C++ sources compiled unmodified at `-O3`.
- Build output: `[510/510] Linking CXX executable test_server_unit; Discovering CppUnitTestFramework tests for test_server_unit` (1,415 test cases discovered).
- Test command: `LD_LIBRARY_PATH=<cuda-stubs>:/usr/lib/x86_64-linux-gnu/stubs <build-dir>/test_server_unit OutputConstraintFixture:: GbnfUtf8Fixture::`
- Test result: **53 passed, 0 failed, 1362 skipped** (43 `OutputConstraintFixture` + 10 `GbnfUtf8Fixture`).

---

## 6. Pass 3 — Post-Review Fixes & Final Verification (on `ddad589d` + working-tree fixes)

After addressing the PR #1379 review findings (`minProperties: 0.0` / `-0.0` / integral & non-finite float handling, and hoisting `_check_unsupported_constraints(comp_schema)` above the `$ref` branch in `allOf`'s `add_component()`):

| Command / Suite | Passed | Failed | Skipped | Sanitizers |
| --- | --- | --- | --- | --- |
| `<build-dir>/test_server_unit OutputConstraintFixture:: GbnfUtf8Fixture::` (1,419 discovered) | **57** | **0** | 1362 | Release (`-O3`) |
| Unmodified `server/test/unit/test_gbnf.cpp` (10 `TEST_CASE`s) | **10** | **0** | 0 | ASan + UBSan |
| Targeted review-fix checks (`minProperties` float/NaN/Inf/null/false + `allOf` `$ref` siblings) | **26** | **0** | 0 | ASan + UBSan |

- `git diff --check`: passed (no whitespace errors or conflict markers).
- Compilation errors: **none**.
- Warnings in modified files: only 1 pre-existing warning in unmodified upstream code:
  `json_schema_grammar.cpp:796:20: warning: unused variable 'start' [-Wunused-variable]` (was line 566 before merging `main`).
- Zero warnings from `_check_unsupported_constraints()` and zero ASan/UBSan findings.

---

## 7. Final Testing Verdict

**PASS — Full CMake `test_server_unit` target rebuilt and verified after PR review fixes (57/57 passed, 0 failed across `OutputConstraintFixture::` and `GbnfUtf8Fixture::`; 10/10 `test_gbnf.cpp` + 26/26 targeted review-fix checks passed under ASan/UBSan).**
Remaining 1,362 unrelated fixtures in `test_server_unit` were skipped locally; GitHub Actions CI (`build` / `check-cpu` on `ubuntu-24.04`) runs full `sm_86` SASS compilation and the entire CPU suite.
