import os
import sys
from pathlib import Path

# Hub の初期化前に認証情報を外し、専用 venv 内へキャッシュを固定する。
for variable in (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_TOKEN_PATH",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_XET_CACHE",
):
    os.environ.pop(variable, None)
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HOME"] = str(Path(sys.prefix) / "hf-home")

import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM


MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"


def load_model_and_tokenizer(device="cuda", dtype=torch.bfloat16):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False
    )
    model = Qwen3_5ForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, token=False, dtype=dtype
    ).to(device).eval()
    return model, tokenizer


# EVOLVE-BLOCK-START
@torch.inference_mode()
def decode_greedy(model, input_ids, max_new_tokens, eos_token_id=None, return_logits=False):
    if not getattr(model, "_compiled_deltanet_rule", False):
        compiled_cache = {}
        for module in model.modules():
            fn = getattr(module, "recurrent_gated_delta_rule", None)
            if fn is not None and getattr(fn, "__name__", None) == "torch_recurrent_gated_delta_rule":
                compiled_fn = compiled_cache.get(fn)
                if compiled_fn is None:
                    compiled_fn = torch.compile(fn)
                    compiled_cache[fn] = compiled_fn
                module.recurrent_gated_delta_rule = compiled_fn
        model._compiled_deltanet_rule = True
    batch_size = input_ids.shape[0]
    generated_ids = input_ids.new_empty((batch_size, max_new_tokens))
    step_logits = None
    if return_logits:
        step_logits = torch.empty(
            (batch_size, max_new_tokens, model.config.vocab_size),
            dtype=model.dtype,
            device=input_ids.device,
        )

    current_ids = input_ids
    past_key_values = None
    finished = None
    if eos_token_id is not None:
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    for step in range(max_new_tokens):
        outputs = model(
            input_ids=current_ids,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
            return_dict=False,
        )
        past_key_values = outputs[1]
        logits = outputs[0][:, -1, :]
        next_ids = logits.argmax(dim=-1)
        if finished is not None:
            # 終了済みの系列を EOS で埋め、固定長の出力を保つ。
            next_ids = next_ids.masked_fill(finished, eos_token_id)
            finished = next_ids == eos_token_id
        generated_ids[:, step] = next_ids
        if step_logits is not None:
            step_logits[:, step, :] = logits
        current_ids = next_ids[:, None]

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
