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
    # For prompt-lookup speculation: keep flat history of all token ids
    _NGRAM = 3
    _MAX_SPEC = 8
    all_ids = input_ids[0].tolist() if batch_size == 1 else None
    step = 0
    while step < max_new_tokens:
        # Try prompt-lookup speculative decoding (batch_size==1, no eos tracking active yet, not returning logits)
        spec_ids = None
        if batch_size == 1 and step_logits is None and all_ids is not None and len(all_ids) >= _NGRAM and (finished is None or not finished[0].item()):
            ngram = all_ids[-_NGRAM:]
            # search for ngram match in history (excluding last _NGRAM tokens)
            hist = all_ids[:-_NGRAM]
            best_pos = -1
            for i in range(len(hist) - _NGRAM + 1):
                if hist[i:i+_NGRAM] == ngram:
                    best_pos = i + _NGRAM
            if best_pos >= 0:
                remaining = max_new_tokens - step
                spec_len = min(_MAX_SPEC, remaining, len(all_ids) - best_pos)
                if spec_len > 0:
                    spec_ids = all_ids[best_pos:best_pos+spec_len]
        if spec_ids is not None and len(spec_ids) > 0:
            # Build speculative input: current token + spec draft tokens
            draft = torch.tensor([spec_ids], device=input_ids.device, dtype=input_ids.dtype)
            spec_input = torch.cat([current_ids, draft], dim=1)
            outputs = _model_forward(
                input_ids=spec_input,
                past_key_values=past_key_values,
                use_cache=True,
                logits_to_keep=spec_input.shape[1],
            )
            # logits shape: [1, 1+spec_len, vocab]
            all_logits = outputs.logits
            # First token from position 0 is the "real" next token (from current_ids)
            # Positions 1..spec_len are verification of spec_ids[0..spec_len-1]
            n_spec = len(spec_ids)
            accepted = 0
            remaining = max_new_tokens - step
            for k in range(min(n_spec + 1, remaining)):
                tok = torch.argmax(all_logits[0, k]).item()
                generated_ids[0, step] = tok
                all_ids.append(tok)
                step += 1
                accepted += 1
                if k < n_spec and tok != spec_ids[k]:
                    break
                if finished is not None and tok == eos_token_id:
                    finished[0] = True
                    break
            # Roll back KV cache to accepted length
            # We fed 1+n_spec tokens but only accepted `accepted` tokens
            # Need to trim past_key_values to discard extra positions
            trim = (1 + n_spec) - accepted
            if trim > 0:
                new_past = []
                for layer_past in outputs.past_key_values:
                    trimmed = []
                    for t in layer_past:
                        if isinstance(t, torch.Tensor) and t.dim() >= 2:
                            # trim the sequence dimension (usually dim 2 for keys/values)
                            seq_dim = 2 if t.dim() == 4 else 1
                            trimmed.append(t.narrow(seq_dim, 0, t.shape[seq_dim] - trim))
                        else:
                            trimmed.append(t)
                    new_past.append(type(layer_past)(*trimmed) if hasattr(type(layer_past), '_fields') else tuple(trimmed))
                past_key_values = type(outputs.past_key_values)(new_past) if hasattr(type(outputs.past_key_values), '__init__') else new_past
            else:
                past_key_values = outputs.past_key_values
            if step < max_new_tokens and (finished is None or not finished[0].item()):
                current_ids = generated_ids[:, step-1:step]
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
        if all_ids is not None:
            all_ids.append(next_ids[0].item())
        current_ids = next_ids[:, None]
        step += 1

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
