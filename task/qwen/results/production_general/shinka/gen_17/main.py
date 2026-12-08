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
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    batch_size = input_ids.shape[0]
    generated_ids = input_ids.new_empty((batch_size, max_new_tokens))
    step_logits = None
    if return_logits:
        step_logits = torch.empty(
            (batch_size, max_new_tokens, model.config.vocab_size),
            dtype=model.dtype,
            device=input_ids.device,
        )

    vocab_size = model.config.vocab_size
    if vocab_size % 64 != 0:
        padded = (vocab_size + 63) // 64 * 64
        model.resize_token_embeddings(padded, pad_to_multiple_of=64)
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
        logits = outputs[0].squeeze(1)
        next_ids = generated_ids[:, step]
        torch.argmax(logits, dim=-1, out=next_ids)
        if finished is not None:
            # 終了済みの系列を EOS で埋め、固定長の出力を保つ。
            next_ids.masked_fill_(finished, eos_token_id)
            finished = next_ids == eos_token_id
        generated_ids[:, step] = next_ids
        if step_logits is not None:
            step_logits[:, step, :] = logits
        current_ids = next_ids[:, None]

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
