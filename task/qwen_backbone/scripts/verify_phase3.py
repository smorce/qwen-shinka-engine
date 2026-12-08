"""公式評価を3回実行し、候補の速度と静的デコードの動作を検証する。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter


TASK_DIR = Path(__file__).resolve().parents[1]
VENV = Path("/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv")
PROTECTED = ("evaluate.py", "prompts_evolve.json", "prompts_holdout.json")
TIME_LIMIT_S = 600
EVALUATE_CHILD = """
import runpy
import sys

sys.prefix = sys.argv.pop(1)
runpy.run_path(sys.argv.pop(1), run_name="__main__")
"""
LIFECYCLE_CHILD = """
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
sys.pycache_prefix = str(Path(sys.argv[3]) / "unused-pycache")
import spike_common
import verify_phase2

spike_common.TASK_DIR = Path(sys.argv[2])
initial = spike_common.load_initial()
expected = spike_common.TASK_DIR / "initial.py"
if Path(initial.__file__).resolve() != expected.resolve():
    raise RuntimeError(f"Expected candidate module at {expected}, got {initial.__file__}")
print(f"Loaded candidate: {initial.__file__}")
torch = initial.torch
assert torch.cuda.is_available(), "CUDA is required"
model, tokenizer = spike_common.load_model()
with torch.inference_mode():
    decode, short, _, first, _ = verify_phase2.check_lifecycle(initial, model, tokenizer)
    verify_phase2.check_fallbacks(initial, model, decode, short, first)
print("Lifecycle and fallback checks passed")
"""


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_object(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return obj


def finite_positive(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value <= sys.float_info.max
        and math.isfinite(value)
    )


def run_child(program, args, log_dir, deadline):
    log_dir.mkdir()
    started = perf_counter()
    result = {
        "directory": str(log_dir),
        "stdout": str(log_dir / "stdout.log"),
        "stderr": str(log_dir / "stderr.log"),
        "returncode": None,
        "timed_out": False,
    }
    with open(result["stdout"], "wb") as stdout, open(result["stderr"], "wb") as stderr:
        try:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(program, 0)
            completed = subprocess.run(
                [str(VENV / "bin/python"), "-EBu", "-c", program, *map(str, args)],
                stdout=stdout, stderr=stderr, timeout=remaining, check=False,
                cwd=log_dir,
            )
            result["returncode"] = completed.returncode
        except subprocess.TimeoutExpired:
            result.update(timed_out=True, error="Verification time limit exceeded.")
        except OSError as exc:
            result["error"] = str(exc)
    result["wall_s"] = perf_counter() - started
    return result


def check_official(result, results_dir):
    result.update(
        correct_path=str(results_dir / "correct.json"),
        metrics_path=str(results_dir / "metrics.json"),
        correct=None,
        token_match_rate=None,
        decode_tok_s=None,
        correctness_passed=False,
        valid_speed=False,
    )
    for key in ("correct", "metrics"):
        try:
            data = read_object(Path(result[f"{key}_path"]))
            if key == "correct":
                result["correct"] = data.get("correct") is True
                error = data.get("error")
                if isinstance(error, str):
                    result["evaluation_error"] = error
            else:
                public = data.get("public")
                if not isinstance(public, dict):
                    raise ValueError("Expected a public metrics object.")
                match = public.get("token_match_rate")
                if finite_positive(match):
                    result["token_match_rate"] = match
                rate = public.get("decode_tok_s")
                if finite_positive(rate):
                    result.update(decode_tok_s=rate, valid_speed=True)
        except (OSError, ValueError) as exc:
            result[f"{key}_error"] = str(exc)
    result["correctness_passed"] = (
        result["returncode"] == 0
        and result["correct"] is True
        and result["token_match_rate"] == 1.0
    )


def verify(candidate_dir, evidence):
    started = perf_counter()
    deadline = started + TIME_LIMIT_S
    candidate = candidate_dir / "initial.py"
    raw_threshold = os.environ.get("BB_MIN_TOKS", "160")
    summary = {
        "candidate": str(candidate),
        "candidate_sha256": None,
        "threshold_input": raw_threshold,
        "threshold_tok_s": None,
        "official_runs": [],
        "median_decode_tok_s": None,
        "official_correctness_passed": False,
        "correctness_passed": False,
        "speed_passed": False,
        "lifecycle_passed": False,
        "protected_files_match": None,
        "passed": False,
        "errors": [],
    }
    try:
        summary["candidate_sha256"] = sha256(candidate)
        try:
            threshold = float(raw_threshold)
        except ValueError as exc:
            raise ValueError("BB_MIN_TOKS must be a finite positive number.") from exc
        if not finite_positive(threshold):
            raise ValueError("BB_MIN_TOKS must be a finite positive number.")
        summary["threshold_tok_s"] = threshold
        mismatches = [
            name for name in PROTECTED
            if not (candidate_dir / name).is_file()
            or (candidate_dir / name).read_bytes() != (TASK_DIR / name).read_bytes()
        ]
        summary["protected_files_match"] = not mismatches
        if mismatches:
            raise ValueError(f"Candidate directory differs from originals: {', '.join(mismatches)}")

        with tempfile.TemporaryDirectory(prefix="reference-", dir=evidence) as temporary:
            reference = Path(temporary)
            prefix = reference / ".venv"
            prefix.mkdir()
            (prefix / "hf-home").symlink_to(VENV / "hf-home", target_is_directory=True)
            for name in ("initial.py", "prompts_holdout.json"):
                (reference / name).write_bytes((TASK_DIR / name).read_bytes())
            summary["reference_sha256"] = sha256(reference / "initial.py")
            for index in range(1, 4):
                run_dir = evidence / f"official-{index}"
                results_dir = run_dir / "results"
                result = run_child(
                    EVALUATE_CHILD,
                    (prefix, TASK_DIR / "evaluate.py", "--program_path", candidate,
                     "--results_dir", results_dir),
                    run_dir, deadline,
                )
                check_official(result, results_dir)
                summary["official_runs"].append(result)

        runs = summary["official_runs"]
        summary["official_correctness_passed"] = all(run["correctness_passed"] for run in runs)
        if all(run["valid_speed"] for run in runs):
            speed = median(run["decode_tok_s"] for run in runs)
            summary.update(median_decode_tok_s=speed, speed_passed=speed >= threshold)
        lifecycle_dir = evidence / "eos-fallback"
        lifecycle = run_child(
            LIFECYCLE_CHILD, (TASK_DIR / "scripts", candidate_dir, lifecycle_dir),
            lifecycle_dir, deadline,
        )
        summary["lifecycle"] = lifecycle
        summary["lifecycle_passed"] = lifecycle["returncode"] == 0
        if sha256(candidate) != summary["candidate_sha256"]:
            raise ValueError("Candidate changed during verification.")
        summary["correctness_passed"] = (
            summary["official_correctness_passed"] and summary["lifecycle_passed"]
        )
        summary["passed"] = summary["correctness_passed"] and summary["speed_passed"]
    except (OSError, ValueError) as exc:
        summary["errors"].append(str(exc))
    finally:
        summary["wall_s"] = perf_counter() - started
        (evidence / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0 if summary["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_directory", type=Path)
    args = parser.parse_args()
    try:
        root = os.environ.get("BB_PHASE3_EVIDENCE_DIR")
        if root:
            root = Path(root).resolve()
            root.mkdir(parents=True, exist_ok=True)
        evidence = Path(tempfile.mkdtemp(prefix="qwen-phase3-", dir=root)).resolve()
        print(f"Evidence directory: {evidence}", flush=True)
        return verify(args.evaluation_directory.resolve(), evidence)
    except OSError as exc:
        print(f"Could not write verification evidence: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
