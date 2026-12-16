"""Tests for check_env_flags.py."""

from __future__ import annotations

import pytest
from check_env_flags import (
    check_changes,
    extract_flags_from_source,
    has_valid_remove_by,
    is_documented,
    parse_doc,
)

BASE_DOC = """\
# Server environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LUCE_EXISTING_KILL` | 1 | KILL SWITCH: legacy switch without remove-by. |
| `LUCE_MOE_TP_*` | unset | BURN-IN: wildcard prefix. |
| `LUCE_DEBUG_STATS` | unset | DEBUG: zero-cost stats. |

## Full inventory (generated)

- `LUCE_INVENTORY_ONLY` - some_file.cpp
"""


def test_extract_single_wrapped_helpers_and_ignores_comments() -> None:
    source = """
    const char * a = std::getenv("LUCE_FOO_BAR");
    int b = env_int_or("GGML_CUDA_NEW_THING", 1);
    bool d = ds4_env_flag_enabled("LUCE_HELPER_FLAG");
    const char * c = std::getenv(
        "LUCE_WRAPPED_FLAG");
    // std::getenv("LUCE_COMMENTED_LINE")
    /* std::getenv("LUCE_COMMENTED_BLOCK") */
    std::fprintf(stderr, "LUCE_LOG_ONLY=1\\n");
    """
    assert extract_flags_from_source(source) == {
        "LUCE_FOO_BAR",
        "GGML_CUDA_NEW_THING",
        "LUCE_HELPER_FLAG",
        "LUCE_WRAPPED_FLAG",
    }


def test_extract_ignores_comment_openers_inside_strings_and_comments() -> None:
    source = """
    // models are read from models/*.gguf
    const char * a = std::getenv("LUCE_AFTER_LINE_COMMENT");
    const char * glob = "models/*.gguf";
    const char * b = std::getenv("LUCE_AFTER_STRING");
    /* doc comment */
    // std::getenv("LUCE_STILL_COMMENTED")
    """
    assert extract_flags_from_source(source) == {
        "LUCE_AFTER_LINE_COMMENT",
        "LUCE_AFTER_STRING",
    }


def test_table_wildcard_and_inventory_matching() -> None:
    documented, _ = parse_doc(BASE_DOC)
    assert is_documented("LUCE_EXISTING_KILL", documented)
    assert is_documented("LUCE_MOE_TP_FOO", documented)
    assert is_documented("LUCE_INVENTORY_ONLY", documented)
    assert not is_documented("LUCE_UNDOCUMENTED", documented)


def test_calendar_date_validation() -> None:
    assert has_valid_remove_by("KILL SWITCH (remove-by: 2027-01-15): =0")
    assert not has_valid_remove_by("KILL SWITCH (remove-by: 2027-99-99): =0")
    assert not has_valid_remove_by("KILL SWITCH (remove-by: 2027-02-30): =0")
    assert not has_valid_remove_by("KILL SWITCH: no date")


def test_rejects_undocumented_new_flag_in_server_and_ggml() -> None:
    changed = {
        "server/src/common/foo.cpp": 'const char * v = std::getenv("LUCE_NEW_SECRET");',
        "server/deps/llama.cpp/ggml/src/ggml-cuda/bar.cu": 'const char * g = std::getenv("GGML_NEW_SECRET");',
    }
    violations = check_changes(changed, set(), BASE_DOC, BASE_DOC)
    assert {v[1] for v in violations} == {"LUCE_NEW_SECRET", "GGML_NEW_SECRET"}


def test_accepts_preexisting_flag_moved_in_diff() -> None:
    changed = {
        "server/src/common/foo.cpp": 'const char * v = std::getenv("LUCE_OLD_UNDOC");',
    }
    violations = check_changes(changed, {"LUCE_OLD_UNDOC"}, BASE_DOC, BASE_DOC)
    assert violations == []


def test_accepts_new_debug_flag_when_documented() -> None:
    new_row = "| `LUCE_NEW_DBG` | unset | DEBUG: prints trace. |"
    head_doc = BASE_DOC + new_row + "\n"
    changed = {
        "server/src/common/foo.cpp": 'const char * v = std::getenv("LUCE_NEW_DBG");',
    }
    violations = check_changes(changed, set(), BASE_DOC, head_doc)
    assert violations == []


@pytest.mark.parametrize(
    "purpose",
    [
        "KILL SWITCH: =0 restores old kernel.",
        "BURN-IN: enables new scheduler path.",
        "KILL SWITCH (burn-in, remove-by: 2027-02-30): invalid date.",
    ],
)
def test_rejects_new_expiring_row_without_valid_remove_by(purpose: str) -> None:
    new_row = f"| `LUCE_NEW_SWITCH` | 1 | {purpose} |"
    head_doc = BASE_DOC + new_row + "\n"
    changed = {
        "server/src/common/foo.cpp": 'const char * v = std::getenv("LUCE_NEW_SWITCH");',
    }
    violations = check_changes(changed, set(), BASE_DOC, head_doc)
    assert len(violations) == 1
    assert violations[0][1] == "LUCE_NEW_SWITCH"
    assert "remove-by: YYYY-MM-DD" in violations[0][2]


def test_rejects_new_alias_added_to_existing_kill_switch_row() -> None:
    head_doc = BASE_DOC.replace(
        "| `LUCE_EXISTING_KILL` |",
        "| `LUCE_EXISTING_KILL` / `LUCE_NEW_ALIAS` |",
    )
    violations = check_changes({}, set(), BASE_DOC, head_doc)
    assert len(violations) == 1
    assert violations[0][1] == "LUCE_NEW_ALIAS"


def test_accepts_new_kill_switch_with_valid_remove_by() -> None:
    new_row = "| `LUCE_NEW_SWITCH` | 1 | KILL SWITCH (remove-by: 2027-01-15): =0 restores old path. |"
    head_doc = BASE_DOC + new_row + "\n"
    changed = {
        "server/src/common/foo.cpp": 'const char * v = std::getenv("LUCE_NEW_SWITCH");',
    }
    violations = check_changes(changed, set(), BASE_DOC, head_doc)
    assert violations == []


def test_ignores_wording_edits_to_preexisting_kill_switch() -> None:
    head_doc = BASE_DOC.replace(
        "KILL SWITCH: legacy switch without remove-by.",
        "KILL SWITCH: clarified wording only.",
    )
    violations = check_changes({}, set(), BASE_DOC, head_doc)
    assert violations == []


def test_ignores_test_files() -> None:
    changed = {
        "server/test/unit/test_foo.cpp": 'const char * v = std::getenv("LUCE_TEST_ONLY");',
    }
    violations = check_changes(changed, set(), BASE_DOC, BASE_DOC)
    assert violations == []
