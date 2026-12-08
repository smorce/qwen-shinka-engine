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
        )
        past_key_values = outputs.past_key_values
        logits = outputs.logits[:, -1, :]
        if step == 0:
            reduce_logits = None
            if logits.is_cuda and logits.dtype == torch.bfloat16 and logits.stride(1) == 1:
                try:
                    import triton
                    import triton.language as tl
                except ImportError:
                    pass
                else:
                    reduce_logits = getattr(decode_greedy, "_reduce_logits", None)
                    if reduce_logits is None:
                        @triton.jit
                        def reduce_logits(
                            scores, candidates, result, row_stride: tl.constexpr,
                            vocab_size: tl.constexpr, tiles: tl.constexpr,
                            block: tl.constexpr, final: tl.constexpr,
                        ):
                            row = tl.program_id(0)
                            tile = tl.program_id(1)
                            lanes = tl.arange(0, block)
                            if final:
                                valid = lanes < tiles
                                indices = tl.load(
                                    candidates + row * tiles + lanes, valid, other=0
                                )
                            else:
                                indices = tile * block + lanes
                                valid = indices < vocab_size
                            values = tl.load(
                                scores + row * row_stride + indices,
                                valid, other=-float("inf"),
                            ).to(tl.float32)
                            nan = values != values
                            first_nan = tl.min(tl.where(valid & nan, lanes, block), 0)
                            best = tl.argmax(
                                tl.where(nan, -float("inf"), values),
                                axis=0, tie_break_left=True,
                            )
                            winner = tl.where(first_nan < block, first_nan, best)
                            if final:
                                index = tl.load(candidates + row * tiles + winner)
                                tl.store(result + row, index.to(tl.int64))
                            else:
                                tl.store(candidates + row * tiles + tile, tile * block + winner)
                        decode_greedy._reduce_logits = reduce_logits
                    vocab_size = logits.shape[1]
                    tile_size = 4096
                    tiles = triton.cdiv(vocab_size, tile_size)
                    candidates = torch.empty(
                        (batch_size, tiles), device=logits.device, dtype=torch.int32
                    )
        if reduce_logits is None:
            next_ids = logits.argmax(dim=-1)
        else:
            next_ids = input_ids.new_empty((batch_size,), dtype=torch.long)
            reduce_logits[(batch_size, tiles)](
                logits, candidates, next_ids, logits.stride(0),
                vocab_size, tiles, tile_size, False, num_warps=4,
            )
            reduce_logits[(batch_size, 1)](
                logits, candidates, next_ids, logits.stride(0),
                vocab_size, tiles, triton.next_power_of_2(tiles), True, num_warps=4,
            )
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
