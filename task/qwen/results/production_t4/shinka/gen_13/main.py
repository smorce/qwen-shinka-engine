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
    prompt_ids = input_ids[0].tolist() if batch_size == 1 else None
    all_ids_list = list(prompt_ids) if prompt_ids is not None else None
    MATCH_LEN = 3
    MAX_SPEC = 5
    def _find_prompt_continuation(all_ids, match_len, max_spec):
        if len(all_ids) < match_len:
            return None
        suffix = all_ids[-match_len:]
        search_in = all_ids[:-match_len]
        for i in range(len(search_in) - match_len, -1, -1):
            if search_in[i:i + match_len] == suffix:
                start = i + match_len
                end = min(start + max_spec, len(all_ids) - match_len)
                if end > start:
                    return all_ids[start:end]
        return None
    step = 0
    while step < max_new_tokens:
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
        tok = next_ids.item() if batch_size == 1 else None
        if all_ids_list is not None:
            all_ids_list.append(tok)
        step += 1
        if batch_size == 1 and finished is not None and finished[0]:
            for s in range(step, max_new_tokens):
                generated_ids[0, s] = eos_token_id
                if step_logits is not None:
                    step_logits[0, s, :] = logits
            step = max_new_tokens
            break
        if batch_size == 1 and step < max_new_tokens and not (finished is not None and finished[0]):
            candidates = _find_prompt_continuation(all_ids_list, MATCH_LEN, min(MAX_SPEC, max_new_tokens - step))
            if candidates:
                spec_ids = torch.tensor([[tok] + candidates], device=input_ids.device)
                spec_out = _model_forward(
                    input_ids=spec_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    logits_to_keep=spec_ids.shape[1],
                )
                spec_logits = spec_out.logits[0]
                verified = spec_logits.argmax(dim=-1)
                n_accepted = 0
                for j in range(len(candidates)):
                    if step + j >= max_new_tokens:
                        break
                    if verified[j].item() == candidates[j]:
                        generated_ids[0, step + j] = candidates[j]
                        if step_logits is not None:
                            step_logits[0, step + j, :] = spec_logits[j]
                        all_ids_list.append(candidates[j])
                        n_accepted += 1
                        if eos_token_id is not None and candidates[j] == eos_token_id:
                            if finished is not None:
                                finished[0] = True
                            n_accepted = j + 1
                            break
                    else:
                        break
                if n_accepted > 0:
                    past_key_values = spec_out.past_key_values
                    last_verified_logits = spec_logits[n_accepted - 1]
                    final_tok = verified[n_accepted - 1].item() if n_accepted - 1 < len(candidates) else None
                    step += n_accepted
                    if step < max_new_tokens and not (finished is not None and finished[0]):
                        last_tok_id = candidates[n_accepted - 1]
                        generated_ids[0, step - 1] = last_tok_id
                        if n_accepted < len(candidates):
                            real_next = verified[n_accepted - 1].item()
                            generated_ids[0, step - 1] = candidates[n_accepted - 1]
                        current_ids = generated_ids[0, step - 1:step].unsqueeze(0)
                    else:
                        current_ids = generated_ids[0, step - 1:step].unsqueeze(0)
                    continue
        current_ids = next_ids[:, None]

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
