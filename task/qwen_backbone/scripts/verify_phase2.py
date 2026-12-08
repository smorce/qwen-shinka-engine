"""実モデルで単一 CUDA グラフの状態、出力とメモリ使用量を検証する。"""

from unittest.mock import patch

from spike_common import build_input, load_initial, load_model, reference_tokens


def assert_output(actual, expected):
    import torch

    assert actual.shape == expected.shape, (actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
    assert actual.device == expected.device, (actual.device, expected.device)
    assert torch.equal(actual, expected), (actual.tolist(), expected.tolist())


def state_for(model):
    import torch

    stream = torch.cuda.current_stream(model.lm_head.weight.device)
    return model._qwen_backbone_static[(stream.device, stream.cuda_stream)]


def assert_progress(initial, state, length, generated):
    assert state.graph is not None
    assert state.head.cursor.item() == generated, "Unexpected generated length"
    assert state.pos_buf.item() == length + generated - 1, "Unexpected replay count"
    assert state.head.overflow.item() <= initial._CAP, "Unexpected head overflow"


def check_lifecycle(initial, model, tokenizer):
    steps, larger_steps = 8, 17
    short = build_input(tokenizer, 24)
    long = build_input(tokenizer, 97)
    first, second, third = [
        reference_tokens(model, ids, count)
        for ids, count in ((short, steps), (long, steps), (short, larger_steps))
    ]
    natural = first[0].tolist()
    middle = next((idx for idx, token in enumerate(natural) if token != natural[0]), None)
    assert middle is not None, "Could not find a token that first appears after step one"

    eos_cases = []
    for idx in (middle, 0):
        eos = natural[idx]
        expected = initial._decode(model, None, short, steps, eos, False)
        padded = first.clone()
        padded[:, idx + 1:].fill_(eos)
        assert_output(expected, padded)
        eos_cases.append((idx + 1, eos, expected))

    decode = initial.decode_greedy
    with patch.object(initial, "_decode", side_effect=AssertionError("Unexpected eager fallback")):
        for generated, eos, expected in eos_cases:
            output = decode(model, short, steps, eos_token_id=eos)
            state = state_for(model)
            assert_output(output, expected)
            assert_progress(initial, state, short.shape[1], generated)
            if generated == 1:
                assert state.graph is original_graph, "Changing EOS recaptured the graph"
            else:
                original_graph = state.graph
            print(f"EOS id={eos}: generated={generated}, replays={generated - 1}, "
                  f"shape={tuple(output.shape)}, tokens={output[0].tolist()}")

        original_history = state.history
        original_capacity = original_history.numel()
        assert steps <= original_capacity < larger_steps
        retained = decode(model, short, steps)
        assert_output(retained, first)
        for ids, expected in ((long, second), (short, first), (long, second)):
            assert_output(decode(model, ids, steps), expected)
            assert state_for(model) is state and state.graph is original_graph
            assert state.history is original_history
            assert_progress(initial, state, ids.shape[1], steps)

        assert_output(decode(model, short, larger_steps), third)
        assert state_for(model) is state
        assert state.graph is not original_graph, "History growth did not replace the graph"
        assert state.history is not original_history, "History growth did not replace the buffer"
        del original_graph, original_history
        grown_graph = state.graph
        grown_history = state.history
        assert grown_history.numel() >= larger_steps
        assert_progress(initial, state, short.shape[1], larger_steps)
        for ids, count, expected in ((long, steps, second), (short, larger_steps, third)):
            assert_output(decode(model, ids, count), expected)
            assert state.graph is grown_graph and state.history is grown_history
            assert_progress(initial, state, ids.shape[1], count)
        assert_output(retained, first)

    print(f"Reuse: input_lengths={[short.shape[1], long.shape[1]]}, "
          f"history_capacities={[original_capacity, grown_history.numel()]}, retained_output=unchanged")
    return decode, short, long, first, second


def check_fallbacks(initial, model, decode, short, expected):
    oversized_steps = initial._MAX_CONTEXT - short.shape[1] + 1
    static_error = AssertionError("Oversized request touched the static path")
    sentinel = object()
    with (
        patch.object(initial, "_static_for", side_effect=static_error),
        patch.object(initial, "_head_for", side_effect=static_error),
        patch.object(initial, "_decode", return_value=sentinel) as eager,
    ):
        assert decode(model, short, oversized_steps) is sentinel
        eager.assert_called_once_with(model, None, short, oversized_steps, None, False)
    print(f"Context limit: total={short.shape[1] + oversized_steps}, eager path confirmed")

    original_stage = initial._StaticDecoder.stage_prefill

    def force_overflow(state, out, length):
        original_stage(state, out, length)
        # prefill の選別が上限を超えたケースを模擬する。
        state.head.overflow.fill_(initial._CAP + 1)

    with (
        patch.object(initial._StaticDecoder, "stage_prefill", force_overflow),
        patch.object(initial, "_decode", wraps=initial._decode) as eager,
    ):
        steps = expected.shape[1]
        output = decode(model, short, steps)
        eager.assert_called_once()
        actual_model, head, ids, count, eos, logits = eager.call_args.args
        assert actual_model is model and head is None and ids is short and count == steps
        assert eos is None and logits is False
        assert_output(output, expected)
    print("Head overflow: full-vocabulary eager replay confirmed")


def check_memory(initial, decode, model, cases):
    import torch

    device = model.lm_head.weight.device
    with patch.object(initial, "_decode", side_effect=AssertionError("Unexpected eager fallback")):
        for ids, expected in cases:
            assert_output(decode(model, ids, expected.shape[1]), expected)
        torch.cuda.synchronize(device)
        samples = [(torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))]
        for ids, expected in cases * 4:
            assert_output(decode(model, ids, expected.shape[1]), expected)
            torch.cuda.synchronize(device)
            samples.append((torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device)))
    print(f"CUDA memory (allocated, reserved bytes): {samples}")
    assert all(allocated <= samples[0][0] for allocated, _ in samples), (
        "CUDA allocated memory increased after warmup"
    )


def main():
    initial = load_initial()
    torch = initial.torch
    assert torch.cuda.is_available(), "CUDA is required"
    model, tokenizer = load_model()
    print(f"GPU={torch.cuda.get_device_name()}, torch={torch.__version__}, CUDA={torch.version.cuda}")
    with torch.inference_mode():
        decode, short, long, first, second = check_lifecycle(initial, model, tokenizer)
        check_fallbacks(initial, model, decode, short, first)
        check_memory(initial, decode, model, ((short, first), (long, second)))
    print("Phase 2 verification passed")


if __name__ == "__main__":
    main()
