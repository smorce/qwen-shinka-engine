import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter
import traceback

# Shinka は評価スクリプトを結果ディレクトリへコピーする。
# 専用 venv の親から、候補とは独立した初期ソースとホールドアウトを参照する。
TASK_DIR = Path(sys.prefix).resolve().parent
sys.path.insert(0, str(TASK_DIR))
from initial import MODEL_ID, load_model_and_tokenizer, torch


START = b"# EVOLVE-BLOCK-START"
END = b"# EVOLVE-BLOCK-END"
MARKER = re.compile(rb"\s*#\s*EVOLVE-BLOCK-(?:START|END)\s*")
MIN_TOKEN_MATCH = 0.98
MAX_PPL_RATIO = 1.01
TIMED_RUNS = 3


def _outside_block(source):
    lines = source.splitlines(keepends=True)
    markers = [
        (index, line.rstrip(b"\r\n"))
        for index, line in enumerate(lines)
        if MARKER.fullmatch(line)
    ]
    if [marker for _, marker in markers] != [START, END]:
        raise ValueError("Expected exactly one ordered pair of EVOLVE-BLOCK markers.")
    (start, _), (end, _) = markers
    return b"".join(lines[: start + 1]), b"".join(lines[end:])


def _load_decode(program_path, source):
    spec = importlib.util.spec_from_file_location("qwen_candidate", program_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load program: {program_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # バイトコードキャッシュを使わず、検査したソースをそのまま実行する。
    exec(compile(source, str(program_path), "exec"), module.__dict__)
    return module.decode_greedy


def _nll_sum(logits, ref_ids):
    log_probs = logits.float().log_softmax(dim=-1)
    return -log_probs.gather(dim=-1, index=ref_ids.unsqueeze(-1)).sum().item()


def _perplexity(nll_sum, token_count):
    try:
        return math.exp(nll_sum / token_count)
    except OverflowError:
        return math.inf


def _check_ids(ids, ref_ids):
    if (
        not isinstance(ids, torch.Tensor)
        or ids.shape != ref_ids.shape
        or ids.device != ref_ids.device
        or ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected integer generated_ids with shape [B, max_new_tokens] on CUDA.")


@torch.inference_mode()
def _evaluate(program_path, public):
    source = program_path.read_bytes()
    if _outside_block(source) != _outside_block((TASK_DIR / "initial.py").read_bytes()):
        raise ValueError("Source outside the EVOLVE-BLOCK differs from initial.py.")

    holdout = json.loads((TASK_DIR / "prompts_holdout.json").read_text(encoding="utf-8"))
    max_new_tokens = holdout["max_new_tokens"]
    model, tokenizer = load_model_and_tokenizer()
    vocab_size = model.config.vocab_size
    inputs = []
    reference_ids = []
    ref_nll = 0.0
    # 候補のロード前に、全プロンプトの参照出力と perplexity を確定する。
    for prompt in holdout["prompts"]:
        input_ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
        length = input_ids.shape[1]
        if not 128 <= length <= 512:
            raise ValueError(f"Holdout prompt {prompt['id']} has {length} tokens; expected 128–512.")
        result = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
        )
        ref_ids = result.sequences[:, length:].clone()
        if ref_ids.shape != (input_ids.shape[0], max_new_tokens):
            raise ValueError("Reference generation did not produce the fixed output length.")
        ref_logits = torch.stack(result.logits, dim=1)
        ref_nll += _nll_sum(ref_logits, ref_ids)
        inputs.append(input_ids)
        reference_ids.append(ref_ids)
        print(f"Reference {prompt['id']}: input_tokens={length}, output_tokens={ref_ids.numel()}")
        del result, ref_logits

    token_count = sum(ids.numel() for ids in reference_ids)
    ref_ppl = _perplexity(ref_nll, token_count)
    if not math.isfinite(ref_ppl):
        raise ValueError("Reference perplexity is not finite.")
    public["ref_ppl"] = ref_ppl

    decode = _load_decode(program_path, source)
    matched_tokens = 0
    cand_nll = 0.0
    modes_match = True
    expected_speed_ids = []
    for input_ids, ref_ids in zip(inputs, reference_ids, strict=True):
        cand_ids, cand_logits = decode(
            model, input_ids.clone(), max_new_tokens, eos_token_id=None, return_logits=True
        )
        _check_ids(cand_ids, ref_ids)
        if (
            not isinstance(cand_logits, torch.Tensor)
            or cand_logits.shape != (*ref_ids.shape, vocab_size)
            or cand_logits.device != ref_ids.device
            or not cand_logits.is_floating_point()
        ):
            raise ValueError("Expected floating step_logits with shape [B, max_new_tokens, vocab] on CUDA.")
        cand_nll += _nll_sum(cand_logits, ref_ids)
        matched_tokens += (cand_ids == ref_ids).sum().item()
        expected_speed_ids.append(cand_ids.clone())
        del cand_logits

        speed_ids = decode(
            model, input_ids.clone(), max_new_tokens, eos_token_id=None, return_logits=False
        )
        _check_ids(speed_ids, ref_ids)
        modes_match &= torch.equal(speed_ids, expected_speed_ids[-1])

    token_match_rate = matched_tokens / token_count
    cand_ppl = _perplexity(cand_nll, token_count)
    ppl_ratio = cand_ppl / ref_ppl
    public.update(
        token_match_rate=token_match_rate,
        cand_ppl=cand_ppl if math.isfinite(cand_ppl) else None,
        ppl_ratio=ppl_ratio if math.isfinite(ppl_ratio) else None,
    )
    if token_match_rate < MIN_TOKEN_MATCH:
        raise ValueError("Candidate token match rate is below 0.98.")
    if not math.isfinite(cand_ppl) or cand_ppl > ref_ppl * MAX_PPL_RATIO:
        raise ValueError("Candidate perplexity exceeds the 1.01 ratio limit or is not finite.")
    if not modes_match:
        raise ValueError("Generated tokens differ between the two return_logits modes.")

    # ホールドアウト全件でウォームアップし、全件のスループットを3回計測する。
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rates = []
    for run in range(1 + TIMED_RUNS):
        run_inputs = [input_ids.clone() for input_ids in inputs]
        torch.cuda.synchronize()
        started = perf_counter()
        outputs = [
            decode(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False)
            for input_ids in run_inputs
        ]
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        for output, expected in zip(outputs, expected_speed_ids, strict=True):
            _check_ids(output, expected)
            if not torch.equal(output, expected):
                raise ValueError("Generated tokens changed after the accuracy checks.")
        if run:
            rate = token_count / elapsed
            rates.append(rate)
            print(f"Timed run {run}: {elapsed:.3f} s, {rate:.3f} tok/s")

    score = median(rates)
    public.update(decode_tok_s=score, vram_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    return score


def main(program_path, results_dir):
    started = perf_counter()
    public = {
        "decode_tok_s": 0.0,
        "token_match_rate": None,
        "ref_ppl": None,
        "cand_ppl": None,
        "ppl_ratio": None,
        "vram_peak_mib": None,
    }
    score, error = 0.0, ""
    print(f"Model: {MODEL_ID}; program: {program_path}")
    try:
        score = _evaluate(program_path, public)
    except Exception as exc:
        error = str(exc) or type(exc).__name__
        if not isinstance(exc, ValueError):
            traceback.print_exc()

    correct = {"correct": not error, "error": error}
    metrics = {"combined_score": score, "public": public}
    results_dir.mkdir(parents=True, exist_ok=True)
    for name, result in (("metrics.json", metrics), ("correct.json", correct)):
        payload = json.dumps(result, indent=2, allow_nan=False)
        (results_dir / name).write_text(payload + "\n", encoding="utf-8")
        print(f"{name}: {payload}")
    print(f"Evaluation wall time: {perf_counter() - started:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True, type=Path)
    parser.add_argument("--results_dir", required=True, type=Path)
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
