"""Qwen3.5-0.8B の固定ホールドアウトで学習済み MTP の一致率を測る。"""

import json
import os
import platform
import shlex
import sys
from copy import deepcopy
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoTokenizer, DynamicCache, Qwen3_5ForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm


HERE = Path(__file__).resolve().parent
VENV = Path("/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv")
MODEL_ID = "Qwen/Qwen3.5-0.8B"
CHECKPOINT = "2fc06364715b967f1860aea9cf38778875588b17"
VOCAB_SIZE = 248320


class MTP(nn.Module):
    def __init__(self, config, snapshot):
        super().__init__()
        config = deepcopy(config)
        config.layer_types = ["full_attention"]
        config._attn_implementation = "sdpa"
        width = config.hidden_size
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(width, config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(width, config.rms_norm_eps)
        self.fc = nn.Linear(2 * width, width, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(config, 0)])
        self.norm = Qwen3_5RMSNorm(width, config.rms_norm_eps)
        self.to(dtype=torch.bfloat16)

        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        weights = {key: shard for key, shard in index["weight_map"].items() if key.startswith("mtp.")}
        expected = self.state_dict()
        if len(weights) != 15 or set(weights) != {"mtp." + name for name in expected}:
            raise ValueError("The indexed MTP tensors do not match the one-layer module.")
        tensors = {}
        for shard in sorted(set(weights.values())):
            with safe_open(snapshot / shard, framework="pt", device="cpu") as file:
                for key, filename in weights.items():
                    if filename != shard:
                        continue
                    name = key.removeprefix("mtp.")
                    tensor = file.get_tensor(key)
                    if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                        raise ValueError(f"Unexpected shape or dtype for {key}: {tensor.shape}, {tensor.dtype}")
                    tensors[name] = tensor
        self.load_state_dict(tensors, strict=True)
        self.weight_shapes = {key: list(tensors[key.removeprefix("mtp.")].shape) for key in sorted(weights)}

    def forward(self, backbone, hidden, tokens, positions, cache):
        old_length = cache.get_seq_length()
        if hidden.shape[:2] != tokens.shape or positions.shape != tokens.shape:
            raise ValueError("Each shifted token must have one source hidden and one position.")
        embedded = self.pre_fc_norm_embedding(backbone.embed_tokens(tokens))
        hidden = self.fc(torch.cat((embedded, self.pre_fc_norm_hidden(hidden)), dim=-1))
        rope = backbone.rotary_emb(hidden, positions)
        # 履歴の先頭の絶対位置は1。KV の添字0には位置1の要素が入る。
        key_positions = torch.arange(1, old_length + tokens.shape[1] + 1, device=tokens.device)
        causal = key_positions.view(1, 1, 1, -1) <= positions[:, None, :, None]
        hidden = self.layers[0](
            hidden, position_embeddings=rope, attention_mask=causal, past_key_values=cache
        )
        if cache.get_seq_length() != old_length + tokens.shape[1]:
            raise ValueError("Unexpected MTP cache length after append.")
        return self.norm(hidden)


def measure_prompt(model, tokenizer, mtp, prompt, steps):
    ids = tokenizer(prompt["text"], return_tensors="pt").input_ids.to("cuda")
    length = ids.shape[1]
    backbone = model.model
    target = backbone(input_ids=ids, use_cache=True)
    target_cache = target.past_key_values
    mtp_cache = DynamicCache()
    positions = torch.arange(length + steps, device=ids.device)[None, :]

    # h_0..h_{L-2} に入力トークン1..L-1を対応付ける。両方の KV はプロンプトごとに新規作成する。
    mtp(backbone, target.last_hidden_state[:, :-1], ids[:, 1:], positions[:, 1:length], mtp_cache)
    hidden = target.last_hidden_state[:, -1:]
    greedy = [model.lm_head(hidden[:, -1]).argmax(dim=-1, keepdim=True)]
    top1, top2, nonfinite, flat = [], [], [], []
    for i in range(steps - 1):
        pos = length + i
        token = greedy[-1]
        if target_cache.get_seq_length() != pos or mtp_cache.get_seq_length() != pos - 1:
            raise ValueError("The target and shifted MTP caches are out of alignment.")
        draft_hidden = mtp(backbone, hidden, token, positions[:, pos:pos + 1], mtp_cache)
        logits = model.lm_head(draft_hidden[:, -1])
        if logits.shape != (1, VOCAB_SIZE) or logits.dtype != torch.bfloat16:
            raise ValueError("Unexpected MTP logits shape or dtype.")
        nonfinite.append(~logits.isfinite().all(dim=-1))
        flat.append((logits == logits[:, :1]).all(dim=-1))
        draft = logits.argmax(dim=-1, keepdim=True)
        top1.append(draft)

        if i < steps - 2:
            # DynamicLayer は torch.cat で差し替えるので、旧参照への復帰で枝を除去できる。
            layer = mtp_cache.layers[0]
            keys, values = layer.keys, layer.values
            try:
                second_hidden = mtp(backbone, draft_hidden, draft, positions[:, pos + 1:pos + 2], mtp_cache)
                second_logits = model.lm_head(second_hidden[:, -1])
                if not second_logits.isfinite().all() or (second_logits == second_logits[:, :1]).all():
                    raise ValueError("Invalid depth-two logits.")
                top2.append(second_logits.argmax(dim=-1, keepdim=True))
            finally:
                layer.keys, layer.values = keys, values

        target = backbone(input_ids=token, past_key_values=target_cache, use_cache=True)
        hidden = target.last_hidden_state
        greedy.append(model.lm_head(hidden[:, -1]).argmax(dim=-1, keepdim=True))

    refs = torch.cat(greedy, dim=1)
    reference = model.generate(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=steps,
        do_sample=False,
        use_cache=True,
        eos_token_id=None,
        pad_token_id=tokenizer.pad_token_id,
    )[:, length:]
    if not torch.equal(refs, reference):
        raise ValueError(f"Target tokens differ from the evaluation path for {prompt['id']}.")

    drafts = torch.cat(top1, dim=1)
    first = drafts == refs[:, 1:]
    second = torch.cat(top2, dim=1) == refs[:, 2:]
    row = {
        "id": prompt["id"],
        "input_tokens": length,
        "reference_tokens": refs.numel(),
        "depth1": {"positions": first.numel(), "matches": first.sum().item()},
        "depth2": {
            "positions": second.numel(),
            "first_token_matches": first[:, :-1].sum().item(),
            "second_token_matches": second.sum().item(),
            "prefix_matches": (first[:, :-1] & second).sum().item(),
        },
    }
    return row, drafts, torch.cat(nonfinite), torch.cat(flat)


@torch.inference_mode()
def main():
    if Path(sys.prefix) != VENV or Path(os.environ.get("HF_HOME", "")) != VENV / "hf-home":
        raise RuntimeError("Run with the specified venv Python and absolute HF_HOME.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    snapshot = Path(snapshot_download(MODEL_ID, revision=CHECKPOINT, local_files_only=True, token=False))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, token=False)
    model = Qwen3_5ForCausalLM.from_pretrained(
        snapshot, dtype=torch.bfloat16, local_files_only=True, token=False
    ).to("cuda").eval()
    if (
        model.config.vocab_size != VOCAB_SIZE
        or tuple(model.lm_head.weight.shape) != (VOCAB_SIZE, 1024)
        or model.lm_head.weight.dtype != torch.bfloat16
        or model.lm_head.weight is not model.model.embed_tokens.weight
        or model.config.mtp_use_dedicated_embeddings
        or model.config.mtp_num_hidden_layers != 1
    ):
        raise ValueError("Unexpected checkpoint MTP configuration or weight tying.")
    if any(name.startswith("mtp.") for name, _ in model.named_parameters()):
        raise RuntimeError("This spike assumes the installed target class does not load MTP.")
    mtp = MTP(model.config, snapshot).to("cuda").eval()
    holdout = json.loads((HERE / "prompts_holdout.json").read_text(encoding="utf-8"))
    steps = holdout["max_new_tokens"]
    if steps != 64 or len(holdout["prompts"]) != 4:
        raise ValueError("Expected four holdout prompts with 64 generated tokens each.")

    rows, drafts, nonfinite, flat = [], [], [], []
    for prompt in holdout["prompts"]:
        row, top1, bad, constant = measure_prompt(model, tokenizer, mtp, prompt, steps)
        print(json.dumps(row), flush=True)
        rows.append(row)
        drafts.append(top1)
        nonfinite.append(bad)
        flat.append(constant)

    depth1 = {key: sum(row["depth1"][key] for row in rows) for key in rows[0]["depth1"]}
    depth1["agreement"] = depth1["matches"] / depth1["positions"]
    depth2 = {key: sum(row["depth2"][key] for row in rows) for key in rows[0]["depth2"]}
    depth2["first_token_agreement"] = depth2["first_token_matches"] / depth2["positions"]
    depth2["prefix_agreement"] = depth2["prefix_matches"] / depth2["positions"]
    checks = {
        "nonfinite_logits_rows": torch.cat(nonfinite).sum().item(),
        "flat_logits_rows": torch.cat(flat).sum().item(),
        "distinct_top1": torch.cat(drafts, dim=1).unique().numel(),
        "tied_target_embedding_and_head": True,
        "mtp_weight_dtype": "bfloat16",
        "mtp_weight_shapes": mtp.weight_shapes,
        "evaluation_reference_matches": sum(row["reference_tokens"] for row in rows),
        "uniform_chance_agreement": 1 / VOCAB_SIZE,
        "agreement_over_uniform_chance": depth1["agreement"] * VOCAB_SIZE,
    }
    if (
        depth1["positions"] != 252 or depth2["positions"] != 248
        or checks["nonfinite_logits_rows"] or checks["flat_logits_rows"]
        or checks["distinct_top1"] < 2 or depth1["agreement"] <= 10 / VOCAB_SIZE
    ):
        raise ValueError(f"Invalid measurement: {depth1}, {depth2}, {checks}")

    result = {
        "model": MODEL_ID,
        "checkpoint": CHECKPOINT,
        "vocab_size": VOCAB_SIZE,
        "mtp_invocation": "Manual strict load of 15 mtp.* tensors via safetensors index, using Transformers Qwen3_5DecoderLayer (full attention, SDPA), Qwen3_5RMSNorm, and the target's tied embedding and LM head.",
        "rerun_command": shlex.join([
            "env", f"HF_HOME={VENV / 'hf-home'}", str(VENV / "bin/python"),
            "-B", "-u", "task/qwen_spec/spike_mtp.py",
        ]),
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "dtype": "bfloat16",
            "mode": "eval + inference_mode",
            "batch_size": 1,
            "tf32": False,
            "target_attention": model.config._attn_implementation,
        },
        "generated_tokens_per_prompt": steps,
        "prompts": rows,
        "depth1": depth1,
        "depth2": depth2,
        "checks": checks,
    }
    (HERE / "SPEC_SPIKE.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
