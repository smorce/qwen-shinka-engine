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
    all_token_ids = input_ids[0].tolist() if batch_size == 1 else None
    NGRAM = 3
    MAX_DRAFT = 8
    current_ids = input_ids
    past_key_values = None
    finished = None
    if eos_token_id is not None:
        finished = torch.zeros(batch_size, dtype=torch.bool, device=input_ids.device)
    step = 0
    while step < max_new_tokens:
        draft_tokens = None
        if all_token_ids is not None and not return_logits and finished is None and len(all_token_ids) >= NGRAM:
            needle = all_token_ids[-NGRAM:]
            for i in range(len(all_token_ids) - NGRAM - 1, -1, -1):
                if all_token_ids[i:i+NGRAM] == needle:
                    start = i + NGRAM
                    end = min(start + MAX_DRAFT, len(all_token_ids) - NGRAM)
                    if start < end:
                        draft_tokens = all_token_ids[start:end]
                    break
        if draft_tokens is not None:
            remaining = max_new_tokens - step
            if len(draft_tokens) > remaining - 1:
                draft_tokens = draft_tokens[:remaining - 1]
            if len(draft_tokens) > 0:
                spec_ids = torch.tensor(draft_tokens, device=current_ids.device, dtype=current_ids.dtype).unsqueeze(0)
                verify_ids = torch.cat([current_ids, spec_ids], dim=1)
                outputs = _model_forward(
                    input_ids=verify_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    logits_to_keep=verify_ids.shape[1],
                )
                greedy_ids = outputs.logits.argmax(dim=-1)[0]
                first_token = greedy_ids[0].item()
                generated_ids[0, step] = first_token
                accepted = 1
                for j in range(len(draft_tokens)):
                    if draft_tokens[j] == greedy_ids[j].item() and step + accepted < max_new_tokens:
                        generated_ids[0, step + accepted] = greedy_ids[j + 1].item()
                        accepted += 1
                    else:
                        break
                all_token_ids.extend(generated_ids[0, step:step+accepted].tolist())
                n_input = verify_ids.shape[1]
                pkv = outputs.past_key_values
                if accepted < n_input:
                    new_pkv = []
                    for layer_kv in pkv:
                        trimmed = []
                        for t in layer_kv:
                            if t.dim() >= 2:
                                seq_dim = 1 if t.dim() == 3 else 2
                                trim_count = n_input - accepted
                                trimmed.append(t.narrow(seq_dim, 0, t.shape[seq_dim] - trim_count))
                            else:
                                trimmed.append(t)
                        new_pkv.append(tuple(trimmed))
                    past_key_values = tuple(new_pkv)
                else:
                    past_key_values = pkv
                current_ids = generated_ids[0, step + accepted - 1:step + accepted].unsqueeze(0)
                step += accepted
                continue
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
        if all_token_ids is not None:
            all_token_ids.append(next_ids.item())
        current_ids = next_ids[:, None]
        step += 1

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
