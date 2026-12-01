"""Regression tests for generation benchmark metrics and report comparisons."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "harness" / "benchmarks"))

import generation_benchmark  # noqa: E402

CASE = {"id": "case-1", "prompt": "Say hello."}
TEXT = "one two three four"


def _response(usage: Any) -> dict[str, Any]:
    response: dict[str, Any] = {
        "choices": [{"message": {"role": "assistant", "content": TEXT}}]
    }
    if usage is not None:
        response["usage"] = usage
    return response


def _run(usage: Any) -> dict[str, Any]:
    with mock.patch.object(
        generation_benchmark, "post_chat", return_value=_response(usage)
    ):
        result = generation_benchmark.run_case(
            CASE,
            base_url="http://127.0.0.1:1/v1",
            api_key="",
            model="test",
            max_tokens=16,
            temperature=0.0,
            timeout=1.0,
            repeats=1,
        )
    return result["runs"][0]


class RunCaseUsageTests(unittest.TestCase):
    def test_valid_usage_is_reported(self) -> None:
        run = _run({"completion_tokens": 12, "prompt_tokens": 5})
        self.assertEqual(run["completion_tokens"], 12)
        self.assertEqual(run["prompt_tokens"], 5)
        self.assertEqual(run["token_count_source"], "usage")
        # A zero prompt count is a valid count, not a bad value.
        self.assertEqual(_run({"completion_tokens": 12, "prompt_tokens": 0})["prompt_tokens"], 0)

    def test_bad_completion_tokens_fall_back_to_word_count(self) -> None:
        # bool is an int subclass; negative is invalid; zero carries no count.
        for value in (True, -3, 0):
            with self.subTest(value=value):
                run = _run({"completion_tokens": value, "prompt_tokens": 5})
                self.assertEqual(run["completion_tokens"], 4)
                self.assertEqual(run["token_count_source"], "approx_words")

    def test_invalid_prompt_tokens_are_dropped(self) -> None:
        for value in (True, -1, "5", 5.0):
            with self.subTest(value=value):
                run = _run({"completion_tokens": 12, "prompt_tokens": value})
                self.assertIsNone(run["prompt_tokens"])

    def test_non_dict_usage_does_not_crash(self) -> None:
        for usage in (None, [], "oops", 7):
            with self.subTest(usage=usage):
                run = _run(usage)
                self.assertEqual(run["completion_tokens"], 4)
                self.assertIsNone(run["prompt_tokens"])
                self.assertEqual(run["token_count_source"], "approx_words")


class PromptBudgetTests(unittest.TestCase):
    def run_prompt_file(self, prompts: Path, *overrides: str):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run.json"
            args = generation_benchmark.build_parser().parse_args([
                "run", "--name", "benchmark", "--url", "http://127.0.0.1:1/v1",
                "--model", "test", "--prompts", str(prompts), "--json-out", str(output),
                *overrides,
            ])
            with (
                mock.patch.object(generation_benchmark, "post_chat", return_value=_response({})) as post,
                redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(generation_benchmark.cmd_run(args), 0)
            limits = [call.kwargs["max_tokens"] for call in post.call_args_list]
            return limits, json.loads(output.read_text(encoding="utf-8"))

    def test_uses_the_shipped_math_suite_budgets(self) -> None:
        prompts = REPO_ROOT / "harness/benchmarks/prompts/bench_math.jsonl"
        expected = [case["max_tokens"] for case in generation_benchmark.load_cases(prompts)]

        limits, report = self.run_prompt_file(prompts)

        self.assertEqual(limits, expected)
        self.assertEqual([case["max_tokens"] for case in report["cases"]], expected)
        self.assertEqual(report["max_tokens"], max(expected))

    def test_prefers_explicit_override_and_retains_default_for_unconfigured_cases(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory) / "prompts.jsonl"
            cases = [CASE, {**CASE, "id": "long", "max_tokens": 1024}]
            prompts.write_text("\n".join(json.dumps(case) for case in cases), encoding="utf-8")

            limits, report = self.run_prompt_file(prompts)
            self.assertEqual(limits, [256, 1024])
            self.assertEqual(report["max_tokens"], 1024)

            limits, report = self.run_prompt_file(prompts, "--max-tokens", "512")
            self.assertEqual(limits, [512, 512])
            self.assertEqual(report["max_tokens"], 512)


class CompareReportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.json_out = self.directory / "compare.json"
        self.md_out = self.directory / "report.md"

    def compare(self, baseline: list[dict], candidate: list[dict]) -> subprocess.CompletedProcess:
        for name, cases in (("baseline", baseline), ("candidate", candidate)):
            (self.directory / f"{name}.json").write_text(
                json.dumps({"name": name, "cases": cases}), encoding="utf-8"
            )
        return subprocess.run(
            [
                sys.executable, str(Path(generation_benchmark.__file__)), "compare",
                "--baseline", str(self.directory / "baseline.json"),
                "--candidate", str(self.directory / "candidate.json"),
                "--json-out", str(self.json_out), "--md-out", str(self.md_out),
            ],
            capture_output=True, text=True, check=False,
        )

    @staticmethod
    def case(case_id: str, passed: bool = True) -> dict:
        return {"id": case_id, "mean_tok_s": 10.0, "expected_pass": passed, "text": "ok"}

    def assert_invalid(self, result: subprocess.CompletedProcess, message: str) -> None:
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.json_out.exists())
        self.assertFalse(self.md_out.exists())

    def test_rejects_mismatched_case_sets(self) -> None:
        for baseline, candidate in (
            (["a", "b"], ["a"]),
            (["a"], ["a", "b"]),
            (["a"], ["b"]),
        ):
            with self.subTest(baseline=baseline, candidate=candidate):
                result = self.compare(
                    [self.case(key) for key in baseline],
                    [self.case(key) for key in candidate],
                )
                self.assert_invalid(result, "case IDs differ")
                self.assertIn(
                    f"missing from candidate: {sorted(set(baseline) - set(candidate))}",
                    result.stderr,
                )
                self.assertIn(
                    f"missing from baseline: {sorted(set(candidate) - set(baseline))}",
                    result.stderr,
                )

    def test_rejects_empty_reports(self) -> None:
        self.assert_invalid(self.compare([], []), "at least one case")

    def test_rejects_duplicate_ids_in_either_report(self) -> None:
        case = self.case("a")
        for baseline, candidate in (([case, case], [case]), ([case], [case, case])):
            with self.subTest(baseline=baseline, candidate=candidate):
                self.assert_invalid(self.compare(baseline, candidate), "duplicate case id: 'a'")

    def test_compares_complete_reports_regardless_of_order(self) -> None:
        result = self.compare(
            [self.case("b"), self.case("a")], [self.case("a"), self.case("b")]
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.json_out.read_text(encoding="utf-8"))
        self.assertEqual([case["id"] for case in report["cases"]], ["a", "b"])
        self.assertEqual(report["summary"]["candidate_expected_pass"], 2)
        self.assertEqual(report["summary"]["mean_speedup"], 1.0)
        self.assertIn("2/2", self.md_out.read_text(encoding="utf-8"))

    def test_preserves_failed_expected_checks(self) -> None:
        result = self.compare([self.case("a")], [self.case("a", passed=False)])
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(self.json_out.read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["candidate_expected_pass"], 0)


class GsmFloatPrecisionTests(unittest.TestCase):
    @staticmethod
    def _score(gold: Any, text: str) -> bool | None:
        correct, _ = generation_benchmark.score_gold_answer(
            {"suite": "gsm", "gold_answer": gold}, text
        )
        return correct

    def test_unequal_large_integers_above_2pow53_do_not_pass(self) -> None:
        self.assertFalse(self._score("9007199254740993", "answer is 9007199254740992"))

    def test_equal_large_integers_pass(self) -> None:
        for gold in ("9007199254740993", "9007199254740992", "12345678901234567890"):
            with self.subTest(gold=gold):
                self.assertTrue(self._score(gold, f"answer is {gold}"))

    def test_off_by_one_in_both_directions(self) -> None:
        self.assertFalse(self._score("9007199254740992", "answer is 9007199254740993"))
        self.assertFalse(self._score("42", "answer is 41"))
        self.assertFalse(self._score("42", "answer is 43"))

    def test_ordinary_integers(self) -> None:
        self.assertTrue(self._score("42", "answer is 42"))
        self.assertTrue(self._score("-7", "answer is -7"))

    def test_equivalent_decimals(self) -> None:
        self.assertTrue(self._score("1.5", "answer is 1.50"))
        self.assertTrue(self._score("2.50", "answer is 2.5"))
        self.assertTrue(self._score("42", "answer is 42.0"))

    def test_exponent_forms(self) -> None:
        self.assertTrue(self._score("1e3", "answer is 1000"))
        self.assertTrue(self._score("1.5e1", "answer is 15"))
        self.assertTrue(self._score("1e-3", "answer is 0.001"))

    def test_tolerance_inside_and_outside(self) -> None:
        self.assertTrue(self._score("1.0", "answer is 1.0000005"))
        self.assertFalse(self._score("1.0", "answer is 1.000002"))

    def test_numeric_gold(self) -> None:
        self.assertTrue(self._score(42, "answer is 42"))
        self.assertTrue(self._score(1.5, "answer is 1.5"))
        self.assertFalse(self._score(9007199254740993, "answer is 9007199254740992"))
        self.assertTrue(self._score(9007199254740993, "answer is 9007199254740993"))

    def test_comma_gold_fallback_and_pred_commas(self) -> None:
        # Gold with commas is not parseable as a number, so the string
        # fallback applies: pred has its commas stripped, so it never
        # equals the raw comma gold.
        self.assertFalse(self._score("1,000", "answer is 1,000"))
        self.assertFalse(self._score("1,000", "answer is 1000"))
        # Pred commas are stripped before scoring.
        self.assertTrue(self._score("1000", "answer is 1,000"))

    def test_invalid_and_nonfinite_golds_return_false(self) -> None:
        for gold, text in (
            ("1/0", "answer is 0"),
            ("1/2", "answer is 0.5"),
            ("abc", "answer is 42"),
            (float("inf"), "answer is 42"),
            (float("nan"), "answer is 42"),
        ):
            with self.subTest(gold=gold):
                self.assertFalse(self._score(gold, text))


if __name__ == "__main__":
    unittest.main()
