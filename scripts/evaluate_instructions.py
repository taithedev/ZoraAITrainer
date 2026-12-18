#!/usr/bin/env python3
"""Score held-out instructions against an existing Zora transformer checkpoint."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ENGINE = Path(__file__).resolve().parents[1] / "internal" / "llm" / "engine.py"
END = "<END>"
SUITE = "zora-instructions-smoke-v1"
# These prompts are for evaluation, not training. Replace or expand them privately
# for launch decisions to reduce memorization and benchmark leakage.
CASES = (
    ("exact-token", "exact", "Reply with only the word cobalt.", "cobalt"),
    ("arithmetic", "exact", "What is 14 + 29? Reply with only the number.", "43"),
    ("ordered-list", "exact", "Put pear, apple, plum in alphabetical order. Reply in one line, comma then space between words.", "apple, pear, plum"),
    ("json-shape", "json", 'Return JSON only: an object with "ready" set to true and "items" set to [2, 5].', {"ready": True, "items": [2, 5]}),
    ("python-hello", "python", "Write only one Python statement that prints hello. No Markdown.", 'print("hello")'),
    ("python-function", "python", "Write only Python code: define double(n) with one return statement returning n * 2. No Markdown.", "def double(n):\n    return n * 2"),
)

COMPACT_SUITE = "zora-instructions-compact-v1"
COMPACT_CASES = (
    ("exact-token", "exact", "Only say mint.", "mint"),
    ("arithmetic", "exact", "17 + 26 =", "43"),
    ("ordered-list", "exact", "A-Z: fig, date, lime", "date, fig, lime"),
)


def prompt_for(instruction, suite=SUITE):
    if suite == COMPACT_SUITE:
        return f"{instruction}\nEnd: {END}\nAnswer:"
    return f"{instruction}\nEnd your answer with {END}.\nAnswer:\n"


def strict_json(text):
    def object_hook(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=object_hook)


def score_content(case, answer):
    _, kind, _, expected = case
    answer = answer.strip()
    if kind == "exact":
        return "pass" if answer == expected else "incorrect_answer"
    if kind == "json":
        try:
            # JSON canonicalization distinguishes true from 1 and rejects extra keys.
            actual = json.dumps(strict_json(answer), sort_keys=True, allow_nan=False)
            wanted = json.dumps(expected, sort_keys=True, allow_nan=False)
            return "pass" if actual == wanted else "incorrect_answer"
        except (ValueError, TypeError, RecursionError):
            return "invalid_json"
    if kind == "python":
        try:
            # Do not execute generated Python. A matching AST is a narrow shape test.
            actual = ast.dump(ast.parse(answer))
            wanted = ast.dump(ast.parse(expected))
            return "pass" if actual == wanted else "incorrect_python_shape"
        except (SyntaxError, ValueError, RecursionError):
            return "invalid_python"
    return "unknown_case_type"


def score(case, output):
    answer, marker, _ = output.partition(END)
    return {
        "answer_result": score_content(case, answer),
        "end_marker_present": bool(marker),
    }


def inspect_context(checkpoint, timeout):
    try:
        result = subprocess.run(
            [sys.executable, str(ENGINE), "inspect-checkpoint", "--model", str(checkpoint)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONUTF8": "1"}, timeout=timeout, check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.decode("utf-8").splitlines():
                if line.startswith("Architecture: "):
                    context = json.loads(line.removeprefix("Architecture: ")).get("context")
                    if type(context) is int and context > 0:
                        return context
    except (ValueError, AttributeError, OSError, subprocess.TimeoutExpired):
        pass
    return None


def generate(checkpoint, case, timeout, tokens, device, suite=SUITE):
    args = [
        sys.executable, str(ENGINE), "generate", "--model", str(checkpoint),
        "--prompt", prompt_for(case[2], suite), "--tokens", str(tokens),
        "--temperature", "0", "--seed", "42", "--device", device,
    ]
    try:
        result = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONUTF8": "1"}, timeout=timeout, check=False,
        )
    except subprocess.TimeoutExpired:
        return "generation_timeout"
    except OSError:
        return "generation_start_failed"
    if result.returncode:
        return "generation_failed"
    return score(case, result.stdout.decode("utf-8", errors="replace"))


def evaluate(checkpoint, *, timeout, tokens, device, context, suite=SUITE, runner=generate):
    results = []
    cases = CASES if suite == SUITE else COMPACT_CASES
    for case in cases:
        prompt_bytes = len(prompt_for(case[2], suite).encode("utf-8"))
        row = {"id": case[0], "kind": case[1], "prompt_bytes": prompt_bytes}
        if context is None:
            row["result"] = "checkpoint_context_unavailable"
        else:
            budget = min(tokens, max(0, context - prompt_bytes))
            row["answer_byte_budget"] = budget
            expected = case[3]
            if case[1] == "json":
                expected = json.dumps(expected, separators=(",", ":"))
            required = len((expected + END).encode("utf-8"))
            if prompt_bytes > context:
                row["result"] = "prompt_exceeds_context"
            elif budget < required:
                row["result"] = "insufficient_answer_budget"
            else:
                outcome = runner(checkpoint, case, timeout, budget, device, suite)
                if isinstance(outcome, dict):
                    row.update(outcome)
                    row["result"] = (
                        row["answer_result"] if row["answer_result"] != "pass"
                        else "pass" if row["end_marker_present"] else "missing_end_marker"
                    )
                else:
                    row["result"] = outcome
        results.append(row)
    scored = sum("answer_result" in row for row in results)
    passed = sum(row["result"] == "pass" for row in results)
    return {
        "suite": suite, "device_requested": device, "temperature": 0, "seed": 42,
        "checkpoint_context_bytes": context, "max_byte_tokens": tokens,
        "timeout_seconds_per_case": timeout, "passed": passed, "total": len(results),
        "scored": scored, "unscored": len(results) - scored,
        "content_passed": sum(row.get("answer_result") == "pass" for row in results),
        "end_marker_present": sum(row.get("end_marker_present") is True for row in results),
        "gate": ("not_scored" if scored == 0 else "incomplete" if scored < len(results)
                 else "pass" if passed == len(results) else "fail"),
        "release_ready": False, "cases": results,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="An existing Zora transformer checkpoint, such as project/model.pt.")
    parser.add_argument("--device", default="cpu", help="Device passed to the engine; default: cpu.")
    parser.add_argument("--tokens", type=int, default=96, help="Maximum byte tokens per answer; default: 96.")
    parser.add_argument("--timeout", type=float, default=60, help="Timeout per answer in seconds; default: 60.")
    parser.add_argument("--suite", choices=(SUITE, COMPACT_SUITE), default=SUITE)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 512 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 300:
        parser.error("tokens must be 1–512 and timeout must be greater than 0 and at most 300 seconds")
    checkpoint = args.model.expanduser().resolve()
    if not checkpoint.is_file():
        parser.error("checkpoint does not exist or is not a file")
    if not ENGINE.is_file():
        parser.error("trainer sources are required; internal/llm/engine.py not found")
    try:
        before = sha256(checkpoint)
        context = inspect_context(checkpoint, args.timeout)
        report = evaluate(checkpoint, timeout=args.timeout, tokens=args.tokens, device=args.device,
                          context=context, suite=args.suite)
        after = sha256(checkpoint)
    except OSError as exc:
        parser.exit(2, f"Checkpoint could not be read: {exc}\n")
    report["checkpoint_sha256"] = before
    report["checkpoint_unchanged"] = before == after
    if not report["checkpoint_unchanged"]:
        report["gate"] = "invalid_checkpoint_changed"
    print(json.dumps(report, indent=2))
    return 0 if report["gate"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
