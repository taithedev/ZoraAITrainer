import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from evaluate_instructions import CASES, END, evaluate, generate, score


def fixture(case):
    expected = case[3]
    return (json.dumps(expected) if case[1] == "json" else expected) + "\n" + END


class InstructionEvaluationTests(unittest.TestCase):
    def test_complete_response_required(self):
        first = CASES[0]
        self.assertEqual(score(first, fixture(first)), "pass")
        self.assertEqual(score(first, first[3]), "missing_end_marker")
        self.assertEqual(score(first, "Sure! cobalt" + END), "incorrect_answer")

    def test_strict_json_types_and_duplicate_keys(self):
        case = next(case for case in CASES if case[1] == "json")
        self.assertEqual(score(case, fixture(case)), "pass")
        self.assertEqual(score(case, '{"ready":1,"items":[2,5]}' + END), "incorrect_answer")
        self.assertEqual(score(case, '{"ready":true,"ready":true,"items":[2,5]}' + END), "invalid_json")

    def test_python_static_shape_only(self):
        case = next(case for case in CASES if case[0] == "python-hello")
        self.assertEqual(score(case, "print('hello')" + END), "pass")
        self.assertEqual(score(case, "print('hello')\nprint('again')" + END), "incorrect_python_shape")

    def test_fixture_is_not_release_readiness(self):
        report = evaluate(Path("fake.pt"), timeout=1, tokens=96, device="cpu",
                          runner=lambda _, case, *rest: score(case, fixture(case)))
        self.assertEqual(report["gate"], "pass")
        self.assertFalse(report["release_ready"])
        self.assertEqual(report["passed"], report["total"])

    @patch("evaluate_instructions.subprocess.run")
    def test_subprocess_has_deterministic_arguments_and_timeout(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout=fixture(CASES[0]).encode())
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu"), "pass")
        self.assertIn("--temperature", run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["timeout"], 1)
        run.side_effect = subprocess.TimeoutExpired([], 1)
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu"), "generation_timeout")
        run.side_effect = None
        run.return_value = subprocess.CompletedProcess([], 2, stdout=b"")
        self.assertEqual(generate(Path("fake.pt"), CASES[0], 1, 96, "cpu"), "generation_failed")


if __name__ == "__main__":
    unittest.main()
