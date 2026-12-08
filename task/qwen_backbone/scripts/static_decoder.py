"""Qwen3.5 の固定長バッファ上で、CUDA グラフ用の decode を1ステップ実行する。"""

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F


class StaticDecoder:
    """バッチ1の BF16 バックボーンと共有 INT8 選別 head を実行する。"""

    @torch.inference_mode()
    def __init__(self, model, initial, max_len=8192, history_cap=256):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

        if max_len < 1 or history_cap < 1:
            raise ValueError("max_len and history_cap must be positive")
        self.backbone = model.model
        self.initial = initial
        self.device = model.lm_head.weight.device
        self.max_len = max_len
        self.history_cap = history_cap
        self.head = initial._head_for(model.lm_head.weight)
        self._token_input = self.head.output[:, None]
        self._apply_rope = qwen.apply_rotary_pos_emb
        self._attention_forward = qwen.ALL_ATTENTION_FUNCTIONS.get_interface(
            model.config._attn_implementation, qwen.eager_attention_forward
        )

        self.pos_buf = torch.zeros(1, device=self.device, dtype=torch.long)
        self.arange_buf = torch.arange(max_len, device=self.device, dtype=torch.long)
        self.hidden_buf = torch.empty((1, 1024), device=self.device, dtype=torch.bfloat16)
        self.history = torch.empty(history_cap, device=self.device, dtype=torch.long)
        self.cos, self.sin = self.backbone.rotary_emb(self.hidden_buf, self.arange_buf[None, :])

        self.layer_states = []
        for layer in self.backbone.layers:
            if layer.layer_type == "linear_attention":
                mixer = layer.linear_attn
                # HF の LinearAttentionLayer は再帰状態も conv と同じ dtype で保持する。
                dtype = mixer.in_proj_qkv.weight.dtype
                conv = torch.zeros(
                    (1, mixer.conv_dim, mixer.conv_kernel_size), device=self.device, dtype=dtype
                )
                recurrent = torch.zeros(
                    (1, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim),
                    device=self.device,
                    dtype=dtype,
                )
                self.layer_states.append((conv, recurrent))
            else:
                attn = layer.self_attn
                shape = (1, attn.config.num_key_value_heads, max_len, attn.head_dim)
                keys = torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
                values = torch.zeros_like(keys)
                self.layer_states.append((keys, values))

    @torch.inference_mode()
    def prefill(self, input_ids, steps):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape (1, L) with L > 0")
        length = input_ids.shape[1]
        if length + steps > self.max_len or steps > self.history_cap:
            raise ValueError("Requested decode exceeds static buffer capacity")
        if steps < 1:
            raise ValueError("steps must be positive")

        out = self.backbone(input_ids=input_ids, past_key_values=None, use_cache=True)
        for layer, state, cache in zip(self.backbone.layers, self.layer_states, out.past_key_values.layers):
            first, second = state
            if layer.layer_type == "linear_attention":
                first.copy_(cache.conv_states)
                second.copy_(cache.recurrent_states)
            else:
                first[:, :, :length].copy_(cache.keys)
                second[:, :, :length].copy_(cache.values)
        self.pos_buf.fill_(length)
        self.initial._reset[(1,)](self.head.overflow, self.head.cursor)
        self.hidden_buf.copy_(out.last_hidden_state[:, -1, :])
        self.head.launch(self.hidden_buf, self.history)

    @staticmethod
    def _gated_delta(mixer, hidden, conv_state, recurrent_state):
        batch, seq_len, _ = hidden.shape
        mixed_qkv = mixer.in_proj_qkv(hidden).transpose(1, 2)
        z = mixer.in_proj_z(hidden).reshape(batch, seq_len, -1, mixer.head_v_dim)
        b = mixer.in_proj_b(hidden)
        a = mixer.in_proj_a(hidden)

        # 本環境では両関数とも Transformers の PyTorch フォールバックを指す。
        mixed_qkv = mixer.causal_conv1d_update(
            mixed_qkv, conv_state, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, mixer.activation
        ).transpose(1, 2)
        query, key, value = mixed_qkv.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
        query = query.reshape(batch, seq_len, -1, mixer.head_k_dim)
        key = key.reshape(batch, seq_len, -1, mixer.head_k_dim)
        value = value.reshape(batch, seq_len, -1, mixer.head_v_dim)
        beta = b.sigmoid()
        g = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
        groups = mixer.num_v_heads // mixer.num_k_heads
        if groups > 1:
            query = query.repeat_interleave(groups, dim=2)
            key = key.repeat_interleave(groups, dim=2)

        core, updated = mixer.recurrent_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=recurrent_state,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        recurrent_state.copy_(updated)
        core = mixer.norm(core.reshape(-1, mixer.head_v_dim), z.reshape(-1, mixer.head_v_dim))
        return mixer.out_proj(core.reshape(batch, seq_len, -1))

    def _attention(self, attn, hidden, keys, values, cos, sin, mask):
        input_shape = hidden.shape[:-1]
        head_shape = (*input_shape, -1, attn.head_dim)
        query, gate = attn.q_proj(hidden).view(*input_shape, -1, attn.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query = attn.q_norm(query.view(head_shape)).transpose(1, 2)
        key = attn.k_norm(attn.k_proj(hidden).view(head_shape)).transpose(1, 2)
        value = attn.v_proj(hidden).view(head_shape).transpose(1, 2)
        query, key = self._apply_rope(query, key, cos, sin)
        keys.index_copy_(2, self.pos_buf, key)
        values.index_copy_(2, self.pos_buf, value)

        output, _ = self._attention_forward(
            attn, query, keys, values, mask,
            dropout=attn.attention_dropout if attn.training else 0.0,
            scaling=attn.scaling,
        )
        output = output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
        return attn.o_proj(output)

    @torch.inference_mode()
    def step(self):
        hidden = self.backbone.embed_tokens(self._token_input)
        cos = self.cos.index_select(1, self.pos_buf)
        sin = self.sin.index_select(1, self.pos_buf)
        # 未来位置を -inf にし、同じマスクを全注意層で共有する。
        mask = (self.arange_buf > self.pos_buf).view(1, 1, 1, self.max_len)
        mask = torch.zeros_like(mask, dtype=hidden.dtype).masked_fill_(mask, float("-inf"))
        for layer, state in zip(self.backbone.layers, self.layer_states):
            residual = hidden
            hidden = layer.input_layernorm(hidden)
            if layer.layer_type == "linear_attention":
                hidden = self._gated_delta(layer.linear_attn, hidden, *state)
            else:
                hidden = self._attention(layer.self_attn, hidden, *state, cos, sin, mask)
            hidden = residual + hidden

            residual = hidden
            hidden = layer.post_attention_layernorm(hidden)
            hidden = residual + layer.mlp(hidden)

        self.hidden_buf.copy_(self.backbone.norm(hidden)[:, -1, :])
        self.head.launch(self.hidden_buf, self.history)
        self.pos_buf.add_(1)

    @torch.inference_mode()
    def capture(self) -> torch.cuda.CUDAGraph:
        """ウォームアップとキャプチャは状態を変更する。再生の前に必ず prefill() をやり直す。"""
        with torch.cuda.device(self.device):
            current = torch.cuda.current_stream(self.device)
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(current)
            with torch.cuda.stream(side):
                self.initial._reset[(1,)](self.head.overflow, self.head.cursor)
                self.head.output.zero_()
                # prefill 前や末尾まで使った後でも、ウォームアップの添字を範囲内に保つ。
                for _ in range(3):
                    self.pos_buf.zero_()
                    self.step()
                self.pos_buf.zero_()
            current.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.step()
        return graph

    def tokens(self, n) -> torch.LongTensor:
        return self.history[:n].clone()[None]

    def overflow(self) -> int:
        return self.head.overflow.item()


def _load_initial(task_dir):
    name = "qwen_backbone_initial"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, task_dir / "initial.py")
    initial = importlib.util.module_from_spec(spec)
    sys.modules[name] = initial
    spec.loader.exec_module(initial)
    return initial


def _layer_difference(decoder, ids, ref, step):
    # 各層直後の隠れ状態を、次の層または最終 norm の入力から取得する。
    boundaries = [layer.input_layernorm for layer in decoder.backbone.layers[1:]]
    boundaries.append(decoder.backbone.norm)
    states = []

    def record(_module, args):
        states.append(args[0][:, -1, :].clone())

    with ExitStack() as hooks:
        for module in boundaries:
            hooks.callback(module.register_forward_pre_hook(record).remove)
        out = decoder.backbone(input_ids=ids, past_key_values=None, use_cache=True)
        for index in range(step):
            states.clear()
            out = decoder.backbone(
                input_ids=ref[:, index:index + 1], past_key_values=out.past_key_values, use_cache=True
            )
        expected = states[:]
        states.clear()
        decoder.prefill(ids, ref.shape[1])
        for index in range(step):
            states.clear()
            decoder.head.output.copy_(ref[:, index])
            decoder.step()

    for index, (actual, wanted) in enumerate(zip(states, expected)):
        if not torch.equal(actual, wanted):
            return str(index + 1)
    return "head"


@torch.inference_mode()
def _selftest():
    task_dir = Path(__file__).resolve().parents[1]
    sys.dont_write_bytecode = True
    initial = _load_initial(task_dir)
    torch.manual_seed(0)
    model, tokenizer = initial.load_model_and_tokenizer()
    prompt = json.loads((task_dir / "prompts_evolve.json").read_text(encoding="utf-8"))
    prompt_ids = tokenizer(prompt["prompts"][0]["text"], add_special_tokens=False)["input_ids"]
    if not prompt_ids:
        raise ValueError("Prompt token list is empty")
    length, steps = 512, 32
    ids = torch.tensor([(prompt_ids * (-(-length // len(prompt_ids))))[:length]], device=model.device)
    ref = initial.decode_greedy(model, ids, steps)

    decoder = StaticDecoder(model, initial)
    decoder.prefill(ids, steps)
    previous_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        for _ in range(1, steps):
            decoder.step()
    finally:
        torch.cuda.set_sync_debug_mode(previous_mode)

    tokens = decoder.tokens(steps)
    if not torch.equal(tokens, ref):
        step = (tokens != ref).nonzero()[0, 1].item()
        layer = _layer_difference(decoder, ids, ref, step)
        print(f"First token mismatch at step {step + 1}, first differing layer: {layer}", file=sys.stderr)
        return 1
    overflow = decoder.overflow()
    if overflow > initial._CAP:
        print(f"Head overflow {overflow} exceeds {initial._CAP}", file=sys.stderr)
        return 1

    pos = decoder.arange_buf[length:length + 1]
    row = model.model.rotary_emb(decoder.hidden_buf, pos[None, None, :].expand(3, 1, 1))
    for table, expected in zip((decoder.cos, decoder.sin), row):
        if not torch.equal(table.index_select(1, pos).view(torch.int16), expected.view(torch.int16)):
            print("RoPE mismatch at step 2, before the first attention layer", file=sys.stderr)
            return 1
    print(f"PASS: {steps} tokens match, head overflow={overflow}, RoPE row matches bitwise")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if not args.selftest:
        parser.error("--selftest is required")
    raise SystemExit(_selftest())
