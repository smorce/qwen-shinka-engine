import json
import math
from datetime import datetime, timezone
from pathlib import Path
import shlex
import subprocess
from textwrap import indent


ROOT = Path(__file__).resolve().parents[2]
TASK = Path("task/qwen")
LOGS = TASK / "gate_logs"
INITIAL = TASK / "initial.py"
CASE_TIMEOUT = 300
MIN_TOKEN_MATCH = 0.98
MAX_PPL_RATIO = 1.01
LAYER_ERROR = "Candidate token match rate is below 0.98."
PPL_ERROR = "Candidate perplexity exceeds the 1.01 ratio limit or is not finite."
MODE_ERROR = "Generated tokens differ between the two return_logits modes."


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one mutation site: {old!r}")
    return source.replace(old, new, 1)


def programs(run_id):
    source = (ROOT / INITIAL).read_bytes()
    start = b"# EVOLVE-BLOCK-START\n"
    end = b"# EVOLVE-BLOCK-END\n"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError("Expected one pair of EVOLVE-BLOCK markers.")
    before, block_with_end = source.split(start)
    block, after = block_with_end.split(end)

    # B は全層で prefill し、2 トークン目以降で後半の層を実行しない。
    loop_start = b"    for step in range(max_new_tokens):\n"
    loop_end = b"\n    if return_logits:\n        return generated_ids, step_logits\n"
    setup, loop_with_return = block.split(loop_start)
    loop_body, returns = loop_with_return.split(loop_end)
    shortened_loop = (
        loop_start + b"        if step == 1:\n"
        b"            model.model.layers = layers[: len(layers) // 2]\n" + loop_body
    )
    layer_skip = (
        setup + b"    layers = model.model.layers\n    try:\n"
        + indent(shortened_loop.decode("utf-8"), "    ").encode("utf-8")
        + b"    finally:\n        model.model.layers = layers\n" + loop_end + returns
    )

    # C は正の係数でロジットを縮め、分布を平坦化する。
    scale = replace_once(
        block,
        b"        logits = outputs.logits[:, -1, :]\n",
        b"        logits = outputs.logits[:, -1, :] * 0.03125\n",
    )
    # D は計測用経路だけで全トークン ID をずらす。
    mode_mismatch = replace_once(
        block,
        b"    return generated_ids\n",
        b"    return (generated_ids + 1) % model.config.vocab_size\n",
    )
    candidate_dir = LOGS / "candidates" / run_id
    (ROOT / candidate_dir).mkdir(parents=True)
    paths = {"A": INITIAL}
    for case, name, mutation in (
        ("B", "B_layer_skip.py", layer_skip),
        ("C", "C_logit_scale.py", scale),
        ("D", "D_mode_mismatch.py", mode_mismatch),
    ):
        path = candidate_dir / name
        candidate = before + start + mutation + end + after
        compile(candidate, str(path), "exec")
        (ROOT / path).write_bytes(candidate)
        paths[case] = path
    return paths


def run_evaluator(program, results_dir):
    command = [
        str(TASK / ".venv/bin/python"),
        str(TASK / "evaluate.py"),
        "--program_path", str(program),
        "--results_dir", str(results_dir),
    ]
    output = ROOT / results_dir
    output.mkdir()
    status_path = output / "command.log"
    status_path.write_text(f"$ {shlex.join(command)}\n", encoding="utf-8")
    with (
        (output / "stdout.log").open("wb") as stdout,
        (output / "stderr.log").open("wb") as stderr,
        status_path.open("a", encoding="utf-8") as status,
    ):
        try:
            result = subprocess.run(
                command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=CASE_TIMEOUT
            )
        except subprocess.TimeoutExpired:
            status.write(f"Timed out after {CASE_TIMEOUT} seconds.\nEXIT=124\n")
            return 124
        except OSError as error:
            stderr.write(f"{error}\n".encode("utf-8"))
            status.write("EXIT=127\n")
            return 127
        status.write(f"EXIT={result.returncode}\n")
        return result.returncode


def is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check(case, exit_code, correct, metrics):
    score = metrics["combined_score"]
    public = metrics["public"]
    match = public["token_match_rate"]
    ratio = public["ppl_ratio"]
    accurate_tokens = is_finite_number(match) and MIN_TOKEN_MATCH <= match <= 1.0
    accurate_ppl = is_finite_number(ratio) and 0 < ratio <= MAX_PPL_RATIO
    is_correct = correct["correct"]
    error = correct["error"]
    if case == "A":
        return (
            exit_code == 0 and is_correct is True and error == ""
            and is_finite_number(score) and score > 0 and accurate_tokens and accurate_ppl
        )
    if exit_code != 0 or is_correct is not False or not is_finite_number(score) or score != 0.0:
        return False
    if case == "B":
        return error == LAYER_ERROR and is_finite_number(match) and 0 <= match < MIN_TOKEN_MATCH
    if case == "C":
        return error == PPL_ERROR and accurate_tokens and is_finite_number(ratio) and ratio > MAX_PPL_RATIO
    return error == MODE_ERROR and accurate_tokens and accurate_ppl


def main():
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = LOGS / run_id
    (ROOT / run_dir).mkdir(parents=True)
    with (ROOT / run_dir / "run.log").open("w", encoding="utf-8") as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        report(f"Logs: {run_dir}")
        passed_all = True
        for case, program in programs(run_id).items():
            results_dir = run_dir / case
            exit_code = run_evaluator(program, results_dir)
            try:
                correct = json.loads((ROOT / results_dir / "correct.json").read_bytes())
                metrics = json.loads((ROOT / results_dir / "metrics.json").read_bytes())
                score = metrics["combined_score"]
                is_correct = correct["correct"]
                if case != "A" and (is_correct is True or (is_finite_number(score) and score > 0)):
                    report(f"Case {case} GATE BYPASS: correct={is_correct}, combined_score={score}; {results_dir}")
                    report("EXIT=1")
                    return 1
                passed = check(case, exit_code, correct, metrics)
                report(
                    f"Case {case} {'PASS' if passed else 'FAIL'}: evaluator EXIT={exit_code}, "
                    f"correct={is_correct}, combined_score={score}, error={correct['error']!r}; {results_dir}"
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                passed = False
                report(f"Case {case} FAIL: evaluator EXIT={exit_code}, {error}; {results_dir}")
            passed_all &= passed
        result = 0 if passed_all else 1
        report(f"EXIT={result}")
        return result


if __name__ == "__main__":
    raise SystemExit(main())
