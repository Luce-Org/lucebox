# Issue #1371 Standalone Pre-CMake Test Snapshot

> **Historical snapshot:** This file records the **initial standalone CPU test pass** executed at commit `0f96f594` / `c5cdb280` *before* CMake/Ninja/CUDA were installed and *before* `main` was merged into the branch (`ddad589d`).
> For the current post-merge, post-review full CMake `test_server_unit` results, see [investigation-report.md](investigation-report.md).

**Repository:** `Luce-Org/lucebox`  
**Issue:** [#1371 — Structured output silently ignores `uniqueItems`, `multipleOf`, `minProperties` and `contains`](https://github.com/Luce-Org/lucebox/issues/1371)  
**Revision at time of snapshot:** `0f96f594` (baseline) vs. `c5cdb280` (initial patch, prior to merge `ddad589d`)
**Date:** 2026-12-31  

---

## 1. Environment (At Time of Initial Standalone Pass)

| Environment | OS | Compiler | Build Tools | JSON Header | GPU Toolkit |
| --- | --- | --- | --- | --- | --- |
| Windows host | `Microsoft Windows NT 10.0.26300.0` | MinGW GCC 6.3.0 (no C++17) | None | Not installed | None |
| WSL2 Ubuntu | `Ubuntu 26.04.1 LTS` (`x86_64`) | `g++ 15.2.0` (C++17) | Not yet installed | `nlohmann-json3-dev` (`3.11.3`) | Not yet installed |

- Note: `.github/workflows/ci.yml:135` notes that `ubuntu-latest` (Ubuntu 26.04) has no NVIDIA CUDA 12.8 apt packages.
- Later passes installed `cmake`, `ninja-build`, `libcurl4-openssl-dev`, `nvidia-cuda-toolkit` (`12.4.131`), and `g++-13` in WSL2 Ubuntu to build and run the full `test_server_unit` target (documented in [investigation-report.md](investigation-report.md)).

---

## 2. Test Inputs & Source Extraction Ranges

At the time of this snapshot (commit `c5cdb280`), `server/test/unit/test_output_constraint.cpp` was 1,387 lines long and contained 43 `OutputConstraintFixture` `TEST_CASE`s. Because `test_server_unit` was not yet built, temporary local driver scripts outside the repository (`<scratch>/repro_1371.cpp` and `<scratch>/run_validation.sh`, not committed to the repo) compiled and ran:

1. `/tmp/baseline_repro` — `<scratch>/repro_1371.cpp` + unmodified `0f96f594:server/src/server/json_schema_grammar.cpp` + `server/src/common/gbnf.cpp`.
2. `/tmp/run_baseline_slice` — `test_unit_main.cpp` + **grammar slice extracted verbatim from `c5cdb280:server/test/unit/test_output_constraint.cpp` lines 88–655 (20 `TEST_CASE`s, including `schema_grammar_rejects_unsupported_constraints` at lines 561–654)** + unmodified `0f96f594` `json_schema_grammar.cpp` + `gbnf.cpp`.
   - The 2 calls to `http_detail::output_constraint_grammar()` were supplied using the function body from `server/src/server/http_server.cpp:3358-3395`.
   - **Post-merge line shift (`ddad589d`):** Merging `main` (`#1344` and `#1359`) added 4 more tests and shifted `test_output_constraint.cpp` to 1,650 lines (47 `TEST_CASE`s): the grammar section moved to lines **90–917** (24 `TEST_CASE`s, with `schema_grammar_rejects_unsupported_constraints` at lines **824–917**; expanded to lines 824–947 after review fixes), and sampler/tokenizer/HTTP tests moved to lines **919–1650** (previously 656–1387).
3. `/tmp/run_fixed_slice` — same 20-case slice from `c5cdb280` + `c5cdb280` `json_schema_grammar.cpp` + `gbnf.cpp` with `-fsanitize=address,undefined`.
4. `/tmp/run_test_gbnf` — **unmodified** `server/test/unit/test_gbnf.cpp` (10 `TEST_CASE`s) + `test_unit_main.cpp` + `gbnf.cpp` + `output_constraint.cpp` + `c5cdb280` `json_schema_grammar.cpp` with `-fsanitize=address,undefined`.
5. `/tmp/after_repro` — `<scratch>/repro_1371.cpp` + `c5cdb280` `json_schema_grammar.cpp` + `gbnf.cpp`.

---

## 3. Sanitized Commands Executed

```bash
# Baseline repro (unmodified 0f96f594)
git -C "$REPO" show 0f96f594:server/src/server/json_schema_grammar.cpp > /tmp/baseline_json_schema_grammar.cpp
g++ -std=c++17 -O2 -Wall -Wextra -I"$REPO/server/src" -I"$REPO/server/src/server" \
  "$SCRATCH/repro_1371.cpp" /tmp/baseline_json_schema_grammar.cpp "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/baseline_repro && /tmp/baseline_repro

# Extracted 20-case grammar slice (c5cdb280 lines 88-655) vs baseline
g++ -std=c++17 -O2 -I"$REPO/server/src" -I"$REPO/server/src/server" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" /tmp/test_output_constraint_grammar_slice.cpp \
  /tmp/baseline_json_schema_grammar.cpp "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/run_baseline_slice && /tmp/run_baseline_slice

# Extracted 20-case grammar slice (c5cdb280 lines 88-655) vs c5cdb280 patch (ASan/UBSan)
g++ -std=c++17 -O2 -fsanitize=address,undefined -I"$REPO/server/src" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" /tmp/test_output_constraint_grammar_slice.cpp \
  "$REPO/server/src/server/json_schema_grammar.cpp" "$REPO/server/src/common/gbnf.cpp" \
  -o /tmp/run_fixed_slice && /tmp/run_fixed_slice

# Unmodified server/test/unit/test_gbnf.cpp (10 TEST_CASEs, ASan/UBSan)
g++ -std=c++17 -O2 -fsanitize=address,undefined -I"$REPO/server/src" -I"$REPO/server/test" \
  "$REPO/server/test/unit/test_unit_main.cpp" "$REPO/server/test/unit/test_gbnf.cpp" \
  "$REPO/server/src/common/gbnf.cpp" "$REPO/server/src/common/output_constraint.cpp" \
  "$REPO/server/src/server/json_schema_grammar.cpp" \
  -o /tmp/run_test_gbnf && /tmp/run_test_gbnf

# Patch repro (4 Issue #1371 schemas)
g++ -std=c++17 -O2 -I"$REPO/server/src" \
  "$SCRATCH/repro_1371.cpp" "$REPO/server/src/server/json_schema_grammar.cpp" \
  "$REPO/server/src/common/gbnf.cpp" -o /tmp/after_repro && /tmp/after_repro
```

---

## 4. Results Recorded in Initial Snapshot

### Baseline (`0f96f594`)
- `/tmp/baseline_repro`: `7`, `[1,1]`, `{}`, and `[2]` were all **ACCEPTED (BUG)**.
- `/tmp/run_baseline_slice`: **19 passed, 1 failed, 0 skipped** (exit code `1`; `schema_grammar_rejects_unsupported_constraints` failed 29 assertions).

### Initial Patch (`c5cdb280`)
- `/tmp/after_repro`: all 4 schemas threw `std::runtime_error` naming the keyword:

| Test | Expected | Actual | Result |
|---|---|---|---|
| `multipleOf` | Reject or enforce correctly | Threw `std::runtime_error` naming `'multipleOf'` | Pass |
| `uniqueItems` | Reject or enforce correctly | Threw `std::runtime_error` naming `'uniqueItems'` | Pass |
| `minProperties` | Reject or enforce correctly | Threw `std::runtime_error` naming `'minProperties'` | Pass |
| `contains` | Reject or enforce correctly | Threw `std::runtime_error` naming `'contains'` | Pass |

- `/tmp/run_fixed_slice` (20 `TEST_CASE`s, ASan + UBSan): **20 passed, 0 failed, 0 skipped**.
- `/tmp/run_test_gbnf` (10 `TEST_CASE`s, ASan + UBSan): **10 passed, 0 failed, 0 skipped**.
- Compilation warnings: only pre-existing unused variable `start` (`json_schema_grammar.cpp:566` at `0f96f594`, shifted to line `796` after merge `ddad589d`).

---

## 5. Superseded By Full CMake Run

The full CMake `test_server_unit` build and post-review test results (57 passed, 0 failed, 1362 skipped across `OutputConstraintFixture:: GbnfUtf8Fixture::`) are documented in [investigation-report.md](investigation-report.md).
