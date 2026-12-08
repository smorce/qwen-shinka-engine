"""spike 用の共通ヘルパ（読込・固定入力・eager 参照）。

initial.py / evaluate.py は変更しない。initial.py は import 時に HF の認証なし取得と
キャッシュ位置を設定するので、torch / transformers より先に load_initial() で読み込む。
"""
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
EXPECTED_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def load_initial():
    mod = sys.modules.get("qwen_backbone_initial")
    if mod is None:
        sys.dont_write_bytecode = True  # task/qwen_backbone/__pycache__ を作らない
        spec = importlib.util.spec_from_file_location("qwen_backbone_initial", TASK_DIR / "initial.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["qwen_backbone_initial"] = mod
        try:
            spec.loader.exec_module(mod)
        except BaseException:
            del sys.modules["qwen_backbone_initial"]
            raise
    assert mod.MODEL_REVISION == EXPECTED_REVISION, mod.MODEL_REVISION
    return mod


def load_model():
    initial = load_initial()
    import torch

    model, tokenizer = initial.load_model_and_tokenizer()
    assert not torch.backends.cuda.matmul.allow_tf32  # 選別 head は TF32 で例外になる
    return model, tokenizer


def build_input(tokenizer, length, device="cuda"):
    load_initial()
    import torch

    prompts = json.loads((TASK_DIR / "prompts_evolve.json").read_text(encoding="utf-8"))["prompts"]
    text = "\n\n".join(p["text"] for p in prompts)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert ids, "empty tokenization"
    reps = -(-length // len(ids))
    ids = (ids * reps)[:length]
    return torch.tensor([ids], dtype=torch.long, device=device)


def reference_tokens(model, input_ids, steps):
    initial = load_initial()
    import torch

    with torch.inference_mode():
        out = initial.decode_greedy(model, input_ids, steps, eos_token_id=None, return_logits=False)
    return out.clone()


def median(xs):
    return float(statistics.median(xs))


def p95(xs):
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * 0.95
    lo, hi = math.floor(k), math.ceil(k)
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))
