import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from evaluate_instructions import CASES, COMPACT_SUITE, END, evaluate, generate, inspect_context, score


def fixture(case):
    expected = case[3]
    return (json.dumps(expected) if case[1] == "json" else expected) + "\n" + END


class InstructionEvaluationTests(unittest.TestCase):
    def test_complete_response_required(self):
        first = CASES[0]
        self.assertEqual(score(first, fixture(first))["answer_result"], "pass")
        self.assertEqual(score(first, first[3]), {"answer_result": "pass", "end_marker_present": False})
        self.assertEqual(score(first, "Sure! cobalt" + END)["answer_result"], "incorrect_answer")

    def test_strict_json_types_and_duplicate_keys(self):
        case = next(case for case in CASES if case[1] == "json")
        self.assertEqual(score(case, fixture(case))["answer_result"], "pass")
        self.assertEqual(score(case, '{"ready":1,"items":[2,5]}' + END)["answer_result"], "incorrect_answer")
        self.assertEqual(score(case, '{"ready":true,"ready":true,"items":[2,5]}' + END)["answer_result"], "invalid_json")

    def test_python_static_shape_only(self):
        case = next(case for case in CASES if case[0] == "python-hello")
        self.assertEqual(score(case, "print('hello')" + END)["answer_result"], "pass")
        self.assertEqual(score(case, "print('hello')\nprint('again')" + END)["answer_result"], "incorrect_python_shape")

    def test_fixture_is_not_release_readiness(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu",
                          context=256, runner=lambda _, case, *rest: score(case, fixture(case)))
        self.assertEqual(report["gate"], "pass")
        self.assertFalse(report["release_ready"])
        self.assertEqual(report["passed"], report["total"])

    @patch("evaluate_instructions.subprocess.run")
    def test_subprocess_has_deterministic_arguments_and_timeout(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout=fixture(CASES[0]).encode())
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu")["answer_result"], "pass")
        self.assertIn("--temperature", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 1)
        run.side_effect = subprocess.TimeoutExpired([], 1)
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu"), "generation_timeout")
        run.side_effect = None
        run.return_value = subprocess.CompletedProcess([], 2, stdout=b"")
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu"), "generation_failed")

    def test_full_suite_is_not_scored_at_64_bytes(self):
        def runner(*args):
            self.fail("truncated prompt was sent to the engine")
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu",
                          context=64, runner=runner)
        self.assertEqual(report["gate"], "not_scored")
        self.assertEqual(report["unscored"], 6)
        self.assertTrue(all(row["result"] == "prompt_exceeds_context" for row in report["cases"]))

    def test_compact_suite_keeps_prompt_in_context(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu",
                          context=64, suite=COMPACT_SUITE,
                          runner=lambda _, case, *rest: score(case, fixture(case)))
        self.assertEqual(report["scored"], 3)
        self.assertEqual(report["gate"], "pass")
        for row in report["cases"]:
            self.assertEqual(row["prompt_bytes"] + row["answer_byte_budget"], 64)

    def test_low_token_budget_is_not_a_model_failure(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=1, device="cpu", context=256,
                          runner=lambda *args: self.fail("ran without space for answer"))
        self.assertEqual(report["gate"], "not_scored")
        self.assertTrue(all(row["result"] == "insufficient_answer_budget" for row in report["cases"]))

    def test_partial_coverage_does_not_pass(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu",
                          context=100, runner=lambda _, case, *rest: score(case, fixture(case)))
        self.assertEqual(report["gate"], "incomplete")
        self.assertGreater(report["passed"], 0)
        self.assertGreater(report["unscored"], 0)

    @patch("evaluate_instructions.subprocess.run")
    def test_context_is_read_from_checkpoint_inspection(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout=b'Architecture: {"context": 64}\n')
        self.assertEqual(inspect_context(Path("fake.pt"), 1), 64)
        self.assertIn("inspect-checkpoint", run.call_args.args[0])
        run.return_value = subprocess.CompletedProcess([], 0, stdout=b'Architecture: {"context": true}\n')
        self.assertIsNone(inspect_context(Path("fake.pt"), 1))

    def test_unavailable_context_is_not_a_model_failure(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu", context=None,
                          runner=lambda *args: self.fail("ran without known context"))
        self.assertEqual(report["gate"], "not_scored")
        self.assertEqual(report["scored"], 0)


if __name__ == "__main__":
    unittest.main()
