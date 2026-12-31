# Issue #1371 Investigation & Fix Report

**Repository:** `Luce-Org/lucebox` (fork: `Pranshu10khtk/lucebox`)  
**Issue:** [#1371 — Structured output silently ignores `uniqueItems`, `multipleOf`, `minProperties` and `contains`](https://github.com/Luce-Org/lucebox/issues/1371)  
**Branch:** `feature/issue-1371-json-schema-constraints` (branched from `upstream/main` at `0f96f594`)  
**Date:** 2026-12-31  

---

## 1. Executive Summary

`luce::common::json_schema_to_grammar()` in `server/src/server/json_schema_grammar.cpp` silently ignored the four JSON Schema keywords `multipleOf`, `uniqueItems`, `minProperties`, and `contains`, producing valid GBNF grammars that accepted outputs violating the caller's schema (`7`, `[1,1]`, `{}`, and `[2]`).

Consistent with the repository's explicit contract in `server/src/server/json_schema_grammar.h` ("Throws `std::runtime_error` when the schema cannot be converted") and recent PRs (`#1331`, `#1283`, `#1323`, `#1216`), this fix **rejects** unsupported uses of those four keywords via `_errors` (throwing `std::runtime_error`, which the HTTP server maps to `400 Bad Request` with `response_format: ...`), while preserving trivial no-ops (`uniqueItems: false`, `minProperties: 0`) and ordinary object property names that happen to share those strings.

All four original failures were reproduced before the fix using `g++ 15.2.0` and `nlohmann-json3-dev` on CPU in WSL Ubuntu. After the fix, all four throw explicit errors naming the offending keyword, and a standalone verification suite compiled with `-O2 -Wall -Wextra -fsanitize=address,undefined` passed **99/99 checks in 11 ms**.

---

## 2. Original Bug Description

From Issue #1371, each of these schemas produced a grammar that accepted an invalid value with no error or warning:

| Schema | Invalid value accepted before fix |
| --- | --- |
| `{"type":"integer","multipleOf":5}` | `7` |
| `{"type":"array","items":{"type":"integer"},"uniqueItems":true}` | `[1,1]` |
| `{"type":"object","minProperties":1}` | `{}` |
| `{"type":"array","items":{"type":"integer"},"contains":{"const":1}}` | `[2]` |

Pydantic commonly emits `uniqueItems: true` for `set[int]` and `multipleOf` for `Field(multiple_of=5)`, so affected schemas occur in normal use.

---

## 3. What Structured Output Means

When a client sends an LLM request with `response_format`, `output_format`, or `text.format`, the server forces the model's token generation to conform to a schema (constrained decoding). At each decode step, `sample_logits()` first draws a token via `sample_logits_chain()` and checks whether the grammar allows it; only if the token is rejected does it mask the logits to allowed tokens (`-INFINITY` for disallowed tokens, trying `content_only=true` first with a fallback to the full mask) and redraw.

---

## 4. What JSON Schema Is

JSON Schema is a declarative vocabulary for describing valid JSON documents (types, object properties, required keys, array item types, bounds, patterns, uniqueness, divisibility, etc.). It is more expressive than a context-free grammar because some keywords express semantic or cross-element relationships.

---

## 5. How Grammar Generation & Matching Work

The end-to-end execution path in Lucebox is:

```text
HTTP Request (response_format / output_format / text.format)
  -> http_detail::request_output_format()      (server/src/server/http_server.cpp:3273)
     Parses into nlohmann::ordered_json to preserve property order.
  -> http_detail::output_format_schema()       (server/src/server/http_server.cpp:3300)
     Normalizes json_object / json_schema / grammar request formats.
  -> HttpServer::attach_output_constraint()    (server/src/server/http_server.cpp:3557)
     Calls output_constraint_grammar(schema, openers) (http_server.cpp:3373).
     Catches std::exception and returns HTTP 400 "response_format: ...".
  -> json_schema_to_grammar() / build_grammar() (server/src/server/json_schema_grammar.cpp:1691, 1699)
     Creates SchemaConverter, calls resolve_refs(), visits schema tree,
     calls converter.check_errors(), and emits GBNF rules.
  -> gbnf::Matcher::compile()                  (server/src/common/gbnf.h:93)
     Parses GBNF text into pushdown rules; rejects bad syntax, missing root, left recursion.
  -> OutputConstraint                          (server/src/common/output_constraint.h:46)
     Used by sample_logits() (server/src/common/sampler.cpp:491-517) for rejection sampling:
     draws first, then masks disallowed tokens and redraws only if the token is rejected.
```

---

## 6. Why Each of the Four Keywords Was Ignored

`SchemaConverter::visit()` (`server/src/server/json_schema_grammar.cpp`) uses an `if / else if` chain matching known keywords and falls back to primitive rules (`integer`, `object`, `array`, etc.) without checking whether unrecognized constraint keywords remain on the schema object:

1. **`multipleOf`** — `{"type":"integer","multipleOf":5}` fell through to the `else` branch (line ~1662–1668), returning `_add_primitive("root", PRIMITIVE_RULES.at("integer"))`.
2. **`uniqueItems`** — `{"type":"array","items":{"type":"integer"},"uniqueItems":true}` matched the `items` branch (line ~1606), which only called `_read_array_bounds()` (`minItems`/`maxItems`) and ignored `uniqueItems`.
3. **`minProperties`** — `{"type":"object","minProperties":1}` skipped the `properties`/`additionalProperties` branch and matched `else if (schema_type == "object")` (line ~1660–1661), returning the generic `object` primitive rule.
4. **`contains`** — `{"type":"array","items":{"type":"integer"},"contains":{"const":1}}` matched the `items` branch (line ~1606) and ignored `contains`.

Additionally, `_warnings` (`json_schema_grammar.cpp:725`, checked in `check_errors()` at lines 1675–1677) is an unused leftover from upstream `llama.cpp` b6500: `check_errors()` prints `_warnings` to `stderr`, but nothing in the file ever appends to `_warnings`. Moreover, `stderr` warnings are invisible to HTTP clients, and warning-only behavior would still produce grammars that accept invalid outputs.

### Why These Cannot Simply Be "Turned On" in GBNF

| Keyword | Exact GBNF feasibility | Technical reason |
| --- | --- | --- |
| `uniqueItems` | Not representable in general | Requires tracking and structurally comparing arbitrary previously emitted JSON values (including numeric equivalence like `1` vs `1.0`, Unicode escapes, and reordered object keys). CFGs lack value memory. |
| `multipleOf` | Not practical in general | Fixed integer divisors require O(m) remainder states in a DFA (and intersection with `minimum`/`maximum`); decimal divisors and scientific notation require exact decimal arithmetic grammar rules and cannot safely use float modulo. |
| `minProperties` | Partial / caveat | For `minProperties: 1` on free-form objects, non-empty syntactic objects have ≥1 distinct key. For `minProperties >= 2` on free-form objects, the `object` rule permits duplicate keys (`{"a":1,"a":2}`), so syntactic pair count ≠ distinct property count. For declared optional properties, exact subsets require combinational or DP rules. |
| `contains` | Partial / caveat | GBNF has no intersection operator (`item ∩ contains`), naive `item* match item*` causes ambiguity/stack blowup in pushdown matching, and full semantics include `minContains`, `maxContains`, and `prefixItems` interaction. |

---

## 7. Root-Cause Analysis & Design Decision

Two related paths existed where these keywords could be dropped:
1. `SchemaConverter::visit()` — direct entry point for root schemas, `properties`, `items`, `prefixItems`, `additionalProperties`, `anyOf`/`oneOf`, `$ref` targets, and single-item `allOf`.
2. `add_component()` inside the multi-item `allOf` merge branch — reads `properties` / `enum` directly without calling `visit()`, so a keyword attached to an `allOf` component would bypass a check placed only in `visit()`.

### Alternatives Considered

- **Option A (Chosen — matches repo convention):** Reject unsupported uses via `_errors` (`std::runtime_error` / HTTP 400), allowing trivial no-ops (`uniqueItems: false`, `minProperties: 0`). Matches `json_schema_grammar.h` and recent PR `#1331` (`2a516295`), `#1283` (`e3a4542f`), `#1323` (`23f1003c`), and `#1216` (`ec4a34c5`).
- **Option B (Hybrid):** Enforce simple exact cases in GBNF (e.g., `minProperties: 1`, small integer `multipleOf`) and reject the rest. Deferred to keep the fix minimal and avoid introducing grammar-size or duplicate-key edge cases before maintainer alignment.
- **Option C (Warnings via `_warnings`):** Print to `stderr` and keep emitting loose grammars. Rejected because it continues accepting invalid JSON (`7`, `[1,1]`, `{}`, `[2]`) and gives HTTP callers no error.

---

## 8. Implementation Details

Added `SchemaConverter::_check_unsupported_constraints(const json & schema)` in `server/src/server/json_schema_grammar.cpp`:

- **`multipleOf`**: Rejects any occurrence. Validates whether the value is a positive finite number (safely distinguishing `is_number_unsigned()`, `is_number_integer()`, and `is_number_float()`) to emit an accurate error message (`Unsupported JSON schema keyword 'multipleOf'` vs `multipleOf must be a positive finite number`).
- **`uniqueItems`**: Allows `false` (no-op). Rejects `true` as unsupported and non-booleans as invalid.
- **`minProperties`**: Allows integer `0` and floating-point `0.0` / `-0.0` (no-op, handling unsigned, signed, and finite float representations safely). Rejects negative values, non-integral/non-finite floats, non-numbers, and positive values (`> 0`).
- **`contains`**: Rejects any occurrence (even `contains: true` is non-trivial because it requires at least one array element).
- Accumulates all errors found on a schema node before returning `false`.
- Called at the top of `SchemaConverter::visit()` (when `schema.is_object()`) — covering every branch including `$ref` siblings, `type` arrays, `properties`, `items`, `prefixItems`, and `minItems`/`maxItems` — and at the top of `add_component()` (before the `$ref` branch) for multi-item `allOf` merges.
- Does **not** inspect keys inside `properties`, `const`, or `enum`, so object property names like `"contains"` or `"multipleOf"` remain ordinary valid keys.

### Classification of the Four Keywords

- **Fully implemented constraints:** None (only trivial no-ops `uniqueItems: false` and `minProperties: 0` / `0.0` / `-0.0` pass through unchanged).
- **Explicitly rejected constraints:** `multipleOf` (all values), `uniqueItems` (`true` or non-boolean), `minProperties` (`> 0`, negative, non-integral, or non-numeric), `contains` (all values).
- **Warning-only constraints:** None.
- **Unresolved / future work:** Grammar-level enforcement of simple exact cases (e.g., `minProperties: 1`, small integer `multipleOf` with bounds intersection) or post-generation JSON validation if maintainers want them supported.

---

## 9. Files Changed

| File | Change |
| --- | --- |
| `server/src/server/json_schema_grammar.cpp` | Added `_check_unsupported_constraints()` (accepting `minProperties: 0` / `0.0` / `-0.0`) and called it at the top of `visit()` and `allOf`'s `add_component()` (before the `$ref` branch). |
| `server/test/unit/test_output_constraint.cpp` | Added `TEST_CASE(OutputConstraintFixture, schema_grammar_rejects_unsupported_constraints)` including `minProperties: 0.0` / `-0.0` / `1.0` / `-1.0` / `NaN` / `Inf` and `allOf` `$ref` sibling regressions. |
| `docs/contributions/issue-1371-investigation-report.md` | This report (added in this PR). |

---

## 10. Tests Added

Added `schema_grammar_rejects_unsupported_constraints` to `server/test/unit/test_output_constraint.cpp`, covering:

- Exact Issue #1371 schemas (verifying exception + keyword name in message).
- Variants: combined with `minimum`/`minItems`/`prefixItems`/`properties`/`additionalProperties`, `type: [...]`, `anyOf`, nested `properties`, tuple `items`, `$ref` sibling, `allOf` component (direct and via `$ref`), and `http_detail::output_constraint_grammar()`.
- Invalid keyword values: `multipleOf: 0`, `-5`, `"5"`, huge `uint64_t`; `uniqueItems: "yes"`; `minProperties: -1`, `1.5`, `"1"`; `contains: true`.
- Multiple unsupported keywords on the same schema reported together.
- Trivial no-ops (`uniqueItems: false`, `minProperties: 0`) still match valid documents.
- Object property names matching those four keywords remain accepted.

---

## 11. Test Results

Environment: WSL Ubuntu (`g++ 15.2.0`, `nlohmann-json3-dev 3.11.3`). Compiled `json_schema_grammar.cpp` and `gbnf.cpp` directly on CPU (no GPU or model required).

### Before Fix (`repro_1371.cpp` — unmodified `upstream/main`)

```text
=== multipleOf ===
Schema: {"type":"integer","multipleOf":5}
  invalid 7 -> ACCEPTED (BUG)
=== uniqueItems ===
Schema: {"type":"array","items":{"type":"integer"},"uniqueItems":true}
  invalid [1,1] -> ACCEPTED (BUG)
=== minProperties ===
Schema: {"type":"object","minProperties":1}
  invalid {} -> ACCEPTED (BUG)
=== contains ===
Schema: {"type":"array","items":{"type":"integer"},"contains":{"const":1}}
  invalid [2] -> ACCEPTED (BUG)
```

### After Fix (`repro_1371_after`)

```text
=== multipleOf ===
  THREW: JSON schema conversion failed:
Unsupported JSON schema keyword 'multipleOf': {"type":"integer","multipleOf":5}
=== uniqueItems ===
  THREW: JSON schema conversion failed:
Unsupported JSON schema keyword 'uniqueItems': {"type":"array","items":{"type":"integer"},"uniqueItems":true}
=== minProperties ===
  THREW: JSON schema conversion failed:
Unsupported JSON schema keyword 'minProperties': {"type":"object","minProperties":1}
=== contains ===
  THREW: JSON schema conversion failed:
Unsupported JSON schema keyword 'contains': {"type":"array","items":{"type":"integer"},"contains":{"const":1}}
```

### Verification & Regression Suite (`verify_1371` with `-O2 -Wall -Wextra -fsanitize=address,undefined`)

```text
Passed: 99, Failed: 0, Elapsed: 11 ms
```

Covers all new rejection tests, no-op tests, property-name collision tests, unused `$defs` test, and regressions for `type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, integer bounds, string `minLength`/`maxLength`/`pattern`, array `items`/`minItems`/`maxItems`/`prefixItems`, nested objects with `$ref`, valid `allOf` merge, and PR `#1331` checks.

**Note on full CMake target:** `server/test/unit/test_output_constraint.cpp` itself includes `tokenizer.h`, `http_server.h`, and `gguf.h`, which require building the broader `server` CMake target. That full CMake build was **not** run in this environment; CI (or a local CMake build) should compile and run `test_output_constraint.cpp` directly before merging.

---

## 12. Compatibility Analysis

- Existing supported schemas behave identically (zero grammar rule changes).
- Schemas that previously relied on these four keywords being silently ignored will now fail fast with `std::runtime_error` (HTTP `400`) instead of returning invalid JSON silently.
- Trivial no-ops (`uniqueItems: false`, `minProperties: 0`) continue to work.
- Unreferenced `$defs` entries are not visited and do not cause spurious errors.

---

## 13. Limitations

- This patch does **not** enforce `multipleOf`, `uniqueItems`, `minProperties`, or `contains` in GBNF; it refuses to emit a misleadingly loose grammar.
- Other JSON Schema keywords not listed in Issue #1371 (e.g., `maxProperties`, `propertyNames`, `dependentRequired`, `if`/`then`/`else`, `not`, `minContains`/`maxContains`, `number` bounds) are intentionally left out of scope to keep this PR tightly focused.
- The `type: "integer"` with `multipleOf: 1` or `required: ["a"]` with `minProperties: 1` cases are currently rejected as unsupported rather than special-cased.
- Full `server` CMake build / `test_output_constraint` target execution was not run locally (only standalone CPU compilation of `json_schema_grammar.cpp` + `gbnf.cpp` with ASan/UBSan).

---

## 14. Final Verdict

**Ready for PR (pending full CMake/CI run of `test_output_constraint`).** The fix is minimal, idiomatic, matches `lucebox`'s explicit-error contract (`#1331`, `#1283`, `#1323`, `#1216`), closes the `allOf` `add_component()` bypass as well as every `visit()` branch, and passes 99/99 standalone ASan/UBSan checks with zero new compiler warnings.

---

## 15. Suggested Pull Request Description

```markdown
## Summary
Fixes #1371 by explicitly rejecting unsupported `multipleOf`, `uniqueItems`, `minProperties`, and `contains` keywords in `json_schema_grammar.cpp` instead of silently dropping them and emitting a grammar that accepts invalid JSON.

Matches the repository's existing contract in `json_schema_grammar.h` and recent schema fixes (#1331, #1283, #1323, #1216): throw `std::runtime_error` (HTTP 400 via `attach_output_constraint()`) when a constraint cannot be enforced.

## Changes
- `server/src/server/json_schema_grammar.cpp`:
  - Add `SchemaConverter::_check_unsupported_constraints()`.
  - Reject `multipleOf` (all values), `uniqueItems` (`true` / non-boolean), `minProperties` (`> 0` / negative / non-integer), and `contains` (all values), reporting invalid value types separately.
  - Keep trivial no-ops (`uniqueItems: false`, `minProperties: 0`) working unchanged.
  - Call from both `visit()` and multi-item `allOf`'s `add_component()`.
- `server/test/unit/test_output_constraint.cpp`:
  - Add `schema_grammar_rejects_unsupported_constraints` covering the four Issue #1371 repros, variants, invalid values, `$ref` siblings, `allOf` components, HTTP wrapper path, no-ops, and property names matching the keyword strings.

## Verification
- Reproduced all four Issue #1371 failures before the fix with standalone `g++ 15.2.0` + `nlohmann-json3-dev` on CPU.
- Verified all four throw `std::runtime_error` naming the keyword after the fix.
- Ran standalone regression + new test checks with `-O2 -Wall -Wextra -fsanitize=address,undefined`: 99 passed, 0 failed (11 ms).
- Note: full `server` CMake target (`test_output_constraint`) was not built locally; relies on CI.

## Notes
- Trivial follow-up question for maintainers: let me know if you prefer warning via `_warnings` or enforcing simple cases (like `minProperties: 1` / small integer `multipleOf`) in a follow-up PR.
```
