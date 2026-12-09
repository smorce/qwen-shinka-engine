"""T2 (e): GatedDeltaNet の再帰まわりの演算精度を切り替える代替経路。

transformers の Qwen3_5GatedDeltaNet.forward（プレフィル経路）と同じアルゴリズム・入力・投影重み・
マスク・キャッシュ条件を保ったまま、次の演算点だけを mode に応じた精度で行う。

- beta sigmoid（通常 BF16 → fp32 モードでは FP32）
- softplus / A の exp / decay g（通常でも FP32。観測して記録する）
- チャンク再帰（transformers の torch フォールバックは内部で FP32 に上げる。観測して記録する）
- 再帰出力（通常は BF16 に丸めてからゲートへ → fp32 モードでは FP32 のまま）
- 出力ゲート（RMSNormGated: 通常は正規化後に BF16 へ丸めて weight を掛ける → fp32 モードでは全て FP32、
  out_proj 入力の直前で BF16 に戻す）

q/k の l2norm、conv1d、各投影はどちらのモードでも BF16 のまま（モデル全体は FP32 化しない）。
"""

import types

POINTS = (
    "beta_sigmoid_input", "beta_sigmoid_output", "softplus_input", "softplus_output",
    "A_exp_output", "decay_g", "l2norm_qk_output", "recurrence_q_input", "recurrence_beta_input",
    "recurrence_g_input", "recurrence_internal_state", "recurrence_output", "recurrent_state_cached",
    "gate_norm_input", "gate_norm_scaled", "gate_silu_output", "gate_product", "out_proj_input",
)
# fp32 モードで FP32 を強制する演算点（out_proj 入力と l2norm は対象外）。
FORCED_FP32 = (
    "beta_sigmoid_output", "softplus_output", "A_exp_output", "decay_g", "recurrence_beta_input",
    "recurrence_g_input", "recurrence_internal_state", "recurrence_output",
    "recurrent_state_cached", "gate_norm_input",
    "gate_norm_scaled", "gate_silu_output", "gate_product",
)


def _forward_factory(torch, hf, mode, observe):
    F = torch.nn.functional
    fp32 = mode == "fp32"

    def note(key, t):
        if observe is not None and key not in observe:
            observe[key] = str(t.dtype)

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        hidden_states = hf.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape
        if cache_params is not None and cache_params.has_previous_state(self.layer_idx):
            raise NotImplementedError("recurrence precision path supports the prefill path only")
        if self.causal_conv1d_fn is not None:
            raise NotImplementedError("causal_conv1d fast path is not mirrored by this path")

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        if cache_params is not None:
            new_conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            cache_params.update_conv_state(new_conv_state, self.layer_idx)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        # beta sigmoid
        b_in = b.float() if fp32 else b
        note("beta_sigmoid_input", b_in)
        beta = b_in.sigmoid()
        note("beta_sigmoid_output", beta)
        # decay: g = -exp(A_log) * softplus(a + dt_bias)（元実装でも FP32）
        sp_in = a.float() + (self.dt_bias.float() if fp32 else self.dt_bias)
        note("softplus_input", sp_in)
        sp = F.softplus(sp_in)
        note("softplus_output", sp)
        a_exp = self.A_log.float().exp()
        note("A_exp_output", a_exp)
        g = -a_exp * sp
        note("decay_g", g)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        # l2norm は元実装と同じくカーネル入力の BF16 のまま行う（元実装はカーネル内で同じ関数を呼ぶ）
        query = hf.l2norm(query, dim=-1, eps=1e-6)
        key = hf.l2norm(key, dim=-1, eps=1e-6)
        note("l2norm_qk_output", query)
        if fp32:
            query, key, value = query.float(), key.float(), value.float()
        note("recurrence_q_input", query)
        note("recurrence_beta_input", beta)
        note("recurrence_g_input", g)
        core_attn_out, last_state = self.chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta, initial_state=None,
            output_final_state=True, use_qk_l2norm_in_kernel=False,
            cu_seqlens=kwargs.get("cu_seq_lens_q"),
        )
        note("recurrence_internal_state", last_state)
        note("recurrence_output", core_attn_out)
        if cache_params is not None:
            cache_params.update_recurrent_state(last_state, self.layer_idx)
            if fp32:
                # キャッシュ層は BF16 の固定バッファへ copy_ するため、FP32 モードでは FP32 のまま保持する
                cache_params.layers[self.layer_idx].recurrent_states = last_state
            note("recurrent_state_cached", cache_params.layers[self.layer_idx].recurrent_states)

        core = core_attn_out.reshape(-1, self.head_v_dim)
        zz = z.reshape(-1, self.head_v_dim)
        norm = self.norm
        if fp32:
            x = core.float()
            note("gate_norm_input", x)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
            x = norm.weight.float() * x
            note("gate_norm_scaled", x)
            gate = F.silu(zz.float())
            note("gate_silu_output", gate)
            x = x * gate
            note("gate_product", x)
            out = x.to(torch.bfloat16)
        else:
            # 元の Qwen3_5RMSNormGated.forward と同じ演算（観測のために展開）
            input_dtype = core.dtype
            x = core.to(torch.float32)
            note("gate_norm_input", x)
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
            x = norm.weight * x.to(input_dtype)
            note("gate_norm_scaled", x)
            gate = F.silu(zz.to(torch.float32))
            note("gate_silu_output", gate)
            x = x * gate
            note("gate_product", x)
            out = x.to(input_dtype)
        note("out_proj_input", out)
        out = out.reshape(batch_size, seq_len, -1)
        return self.out_proj(out)

    return forward


class recurrence_precision:
    """with 文の間だけ全 GatedDeltaNet 層の forward を指定精度の代替経路に差し替える。"""

    def __init__(self, torch, model, mode, observe=None):
        import transformers.models.qwen3_5.modeling_qwen3_5 as hf

        if mode not in ("bf16", "fp32"):
            raise ValueError(f"Unknown recurrence precision mode: {mode}")
        self.mods = [layer.linear_attn for layer in model.model.layers
                     if getattr(layer, "layer_type", None) == "linear_attention"]
        self.fn = _forward_factory(torch, hf, mode, observe)

    def __enter__(self):
        for m in self.mods:
            m.forward = types.MethodType(self.fn, m)
        return self

    def __exit__(self, *exc):
        for m in self.mods:
            m.__dict__.pop("forward", None)
        return False


def backend_info(model):
    """通常経路と代替経路が使うバックエンドの記録。"""
    import transformers.models.qwen3_5.modeling_qwen3_5 as hf

    m = next(layer.linear_attn for layer in model.model.layers
             if getattr(layer, "layer_type", None) == "linear_attention")
    fn = m.chunk_gated_delta_rule
    return {
        "fla_available": hf.chunk_gated_delta_rule is not None,
        "causal_conv1d_available": hf.causal_conv1d_fn is not None,
        "fast_path_available": bool(hf.is_fast_path_available),
        "chunk_rule": f"{fn.__module__}.{fn.__name__}",
        "gate_norm_class": type(m.norm).__name__,
        "conv": "torch.nn.Conv1d depthwise (BF16) + F.silu, causal_conv1d_fn is None",
        "alternate_path": "protocol_recurrence.recurrence_precision: same prefill algorithm and the "
                          "same chunk rule function, precision of listed points switched by mode",
        "note": "teacher forcing is a single prefill forward, so the chunked rule (chunk_size=64) "
                "is the recurrence used; the recurrent (decode) rule is not exercised and the "
                "cached final state is not read back within the scored forward",
        "cache_state_storage": "transformers LinearAttentionLayer copies the final state into a "
                               "BF16 buffer (normal path); the fp32 mode keeps the FP32 tensor",
    }
