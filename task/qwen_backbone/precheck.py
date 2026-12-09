import importlib.util
from pathlib import Path
import sys
import traceback

from initial import load_model_and_tokenizer, torch


def load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location("qwen_precheck_candidate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load candidate: {path}")
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    # キャッシュ済みバイトコードを使わず、指定された候補のソースを実行する。
    exec(compile(path.read_bytes(), str(path), "exec"), candidate.__dict__)
    return candidate


@torch.inference_mode()
def check(path: Path) -> None:
    candidate = load_candidate(path)
    model, tokenizer = load_model_and_tokenizer(device="cuda", dtype=torch.bfloat16)
    prompt = "Explain how ocean currents redistribute heat and affect local weather. "
    input_ids = tokenizer(
        prompt * 128, truncation=True, max_length=512, return_tensors="pt"
    ).input_ids.to("cuda")
    if input_ids.shape != (1, 512):
        raise ValueError(f"Expected input shape [1, 512], got {list(input_ids.shape)}.")

    fast_ids = candidate.decode_greedy(
        model, input_ids.clone(), 16, eos_token_id=None, return_logits=False
    )
    # 2回目の呼び出しが候補の再利用バッファを上書きしても比較できるようにする。
    if isinstance(fast_ids, torch.Tensor):
        fast_ids = fast_ids.clone()
    logits_ids, _ = candidate.decode_greedy(
        model, input_ids.clone(), 16, eos_token_id=None, return_logits=True
    )
    if not isinstance(fast_ids, torch.Tensor) or fast_ids.shape != (1, 16):
        raise ValueError("Expected token tensor with shape [1, 16] with return_logits=False.")
    if not isinstance(logits_ids, torch.Tensor) or logits_ids.shape != (1, 16):
        raise ValueError("Expected token tensor with shape [1, 16] with return_logits=True.")
    if not torch.equal(fast_ids, logits_ids):
        raise ValueError(
            "Token sequences differ between return_logits=False and return_logits=True: "
            f"{fast_ids.tolist()} vs {logits_ids.tolist()}."
        )


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("Usage: precheck.py <candidate.py>")
        check(Path(sys.argv[1]).resolve())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print("Precheck passed: both decode modes produced the same 16 tokens.")
