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
    batch_size = input_ids.shape[0]
    generated_ids = input_ids.new_empty((batch_size, max_new_tokens))
    step_logits = None
    if return_logits:
        step_logits = torch.empty(
            (batch_size, max_new_tokens, model.config.vocab_size),
            dtype=model.dtype,
            device=input_ids.device,
        )

    _model_forward = model.__call__
    current_ids = input_ids
    past_key_values = None
    finished = None
    if eos_token_id is not None:
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    all_token_ids = input_ids.clone()
    SPEC_NGRAM = 3
    MAX_SPEC = 8
    step = 0
    while step < max_new_tokens:
        spec_ids = None
        n_spec = 0
        if batch_size == 1 and step > 0 and not return_logits and (finished is None or not finished.any()):
            last_ngram = all_token_ids[0, -SPEC_NGRAM:].tolist()
            seq = all_token_ids[0].tolist()
            seq_len = len(seq) - SPEC_NGRAM
            for i in range(seq_len - 1, -1, -1):
                if seq[i:i+SPEC_NGRAM] == last_ngram:
                    match_start = i + SPEC_NGRAM
                    match_end = min(len(seq), match_start + min(MAX_SPEC, max_new_tokens - step))
                    if match_end > match_start:
                        spec_ids = all_token_ids[:, match_start:match_end]
                        n_spec = spec_ids.shape[1]
                    break
        if n_spec > 0:
            draft_input = torch.cat([current_ids, spec_ids], dim=1)
            outputs = _model_forward(
                input_ids=draft_input,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=n_spec + 1,
            )
            past_key_values = outputs.past_key_values
            all_logits = outputs.logits
            verified = torch.argmax(all_logits[:, 0, :], dim=-1)
            generated_ids[:, step] = verified
            accepted = 1
            for k in range(n_spec):
                if verified.item() == spec_ids[0, k].item():
                    accepted += 1
                    if step + accepted - 1 < max_new_tokens:
                        nxt = torch.argmax(all_logits[:, k + 1, :], dim=-1)
                        generated_ids[:, step + accepted - 1] = nxt
                        verified = nxt
                    else:
                        break
                else:
                    break
            rollback = n_spec + 1 - accepted
            if rollback > 0:
                if hasattr(past_key_values, 'crop'):
                    past_key_values.crop(-rollback)
                else:
                    new_kv = []
                    for layer_kv in past_key_values:
                        new_kv.append(tuple(t[:, :, :-rollback, ...] if t.dim() >= 3 else t[..., :-rollback, :] if t.dim() >= 2 else t for t in layer_kv))
                    past_key_values = type(past_key_values)(new_kv) if not isinstance(past_key_values, list) else new_kv
            new_tokens = generated_ids[:, step:step+accepted]
            all_token_ids = torch.cat([all_token_ids, new_tokens], dim=1)
            current_ids = generated_ids[:, step+accepted-1:step+accepted]
            step += accepted
        else:
            outputs = _model_forward(
                input_ids=current_ids,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_ids = generated_ids[:, step]
            torch.argmax(logits, dim=-1, out=next_ids)
            if finished is not None:
                next_ids.masked_fill_(finished, eos_token_id)
                torch.eq(next_ids, eos_token_id, out=finished)
            if step_logits is not None:
                step_logits[:, step, :] = logits
            all_token_ids = torch.cat([all_token_ids, next_ids.unsqueeze(1)], dim=1)
            current_ids = next_ids[:, None]
            step += 1

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
