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
    for step in range(max_new_tokens):
        outputs = _model_forward(
            input_ids=current_ids,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        next_ids = generated_ids[:, step]
        if step == 0:
            use_tiled_argmax = False
            if (
                batch_size == 1
                and logits.is_cuda
                and logits.dtype == torch.bfloat16
                and logits.stride(-1) == 1
            ):
                try:
                    import triton
                    import triton.language as tl
                except ImportError:
                    pass
                else:
                    use_tiled_argmax = True
                    @triton.jit
                    def reduce_vocab_tiles(
                        Logits, Scores, Indices, vocab_size: tl.constexpr,
                        tile_size: tl.constexpr,
                    ):
                        tile = tl.program_id(0)
                        offsets = tile * tile_size + tl.arange(0, tile_size)
                        valid = offsets < vocab_size
                        scores = tl.load(
                            Logits + offsets, valid, other=-float("inf")
                        ).to(tl.float32)
                        is_nan = scores != scores
                        numeric = tl.where(is_nan, -float("inf"), scores)
                        best_score = tl.max(numeric, axis=0)
                        first_nan = tl.min(
                            tl.where(is_nan, offsets, vocab_size), axis=0
                        )
                        first_best = tl.min(
                            tl.where(valid & (numeric == best_score), offsets, vocab_size),
                            axis=0,
                        )
                        has_nan = first_nan < vocab_size
                        tl.store(Scores + tile, tl.where(has_nan, float("nan"), best_score))
                        tl.store(Indices + tile, tl.where(has_nan, first_nan, first_best))
                    @triton.jit
                    def select_vocab_winner(
                        Scores, Indices, Result, tile_count: tl.constexpr,
                        block_size: tl.constexpr,
                    ):
                        tiles = tl.arange(0, block_size)
                        valid = tiles < tile_count
                        scores = tl.load(Scores + tiles, valid, other=-float("inf"))
                        indices = tl.load(Indices + tiles, valid, other=2147483647)
                        is_nan = scores != scores
                        numeric = tl.where(is_nan, -float("inf"), scores)
                        best_score = tl.max(numeric, axis=0)
                        first_nan = tl.min(
                            tl.where(is_nan, indices, 2147483647), axis=0
                        )
                        first_best = tl.min(
                            tl.where(valid & (numeric == best_score), indices, 2147483647),
                            axis=0,
                        )
                        tl.store(
                            Result, tl.where(first_nan < 2147483647, first_nan, first_best)
                        )
                    vocab_size = logits.shape[-1]
                    tile_size = 2048
                    tile_count = triton.cdiv(vocab_size, tile_size)
                    tile_scores = torch.empty(
                        tile_count, dtype=torch.float32, device=logits.device
                    )
                    tile_indices = torch.empty(
                        tile_count, dtype=torch.int32, device=logits.device
                    )
                    winner_block_size = triton.next_power_of_2(tile_count)
        if use_tiled_argmax:
            with torch.cuda.device(logits.device):
                reduce_vocab_tiles[(tile_count,)](
                    logits, tile_scores, tile_indices, vocab_size, tile_size
                )
                select_vocab_winner[(1,)](
                    tile_scores, tile_indices, next_ids, tile_count, winner_block_size
                )
        else:
            torch.argmax(logits, dim=-1, out=next_ids)
        if finished is not None:
            next_ids.masked_fill_(finished, eos_token_id)
            torch.eq(next_ids, eos_token_id, out=finished)
        if step_logits is not None:
            step_logits[:, step, :] = logits
        current_ids = next_ids[:, None]

    if return_logits:
        return generated_ids, step_logits
    return generated_ids
# EVOLVE-BLOCK-END
