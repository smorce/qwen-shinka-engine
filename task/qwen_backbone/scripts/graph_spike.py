"""単一 CUDA グラフで固定入力の照合とステップ計時を行う。"""

import json
import math
import sys

import spike_common


CONTEXTS = (512, 4096)
REFERENCE_STEPS = 64
TIMING_CONTEXT = 512
WARMUP_REPLAYS = 30
TIMED_REPLAYS = 256
HISTORY_CAP = 1 + WARMUP_REPLAYS + TIMED_REPLAYS
MAX_LEN = 8192
TIME_LIMIT_MS = 6.00


def grouped_decode_attention(module, query, key, value, mask, *, dropout, scaling):
    """1トークンのクエリを KV ヘッドごとにまとめて固定長注意を計算する。"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    batch, query_heads, _, head_dim = query.shape
    # 各グループのクエリは同じ KV と位置マスクを参照する。
    grouped_query = query.reshape(batch, key.shape[1], module.num_key_value_groups, head_dim)
    # 短いクエリと全長のマスクでは、RTX 4090 上で MATH の方が速かった。
    with sdpa_kernel(SDPBackend.MATH):
        output = scaled_dot_product_attention(
            grouped_query, key, value, attn_mask=mask, dropout_p=dropout, scale=scaling
        )
    return output.reshape(batch, 1, query_heads, head_dim), None


def read_state(decoder, context, replays):
    # 呼び出し側でストリームを同期してから、GPU 上の状態を読み戻す。
    return {
        "position": decoder.pos_buf.item(),
        "expected_position": context + replays,
        "head_cursor": decoder.head.cursor.item(),
        "expected_head_cursor": 1 + replays,
        "head_overflow": decoder.overflow(),
    }


def state_advanced(state):
    return (
        state["position"] == state["expected_position"]
        and state["head_cursor"] == state["expected_head_cursor"]
    )


def run(result, progress):
    initial = spike_common.load_initial()
    import torch
    from static_decoder import StaticDecoder

    progress.update(stage="load_model")
    model, tokenizer = spike_common.load_model()
    device = model.lm_head.weight.device
    meta = result["meta"]
    meta.update(
        model_id=initial.MODEL_ID,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        device=str(device),
        head_cap=initial._CAP,
    )
    failures = result["failures"]

    progress.update(stage="create_stream")
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

    with torch.cuda.stream(stream), torch.inference_mode():
        meta["gpu"] = torch.cuda.get_device_name(device)
        inputs, references = {}, {}
        for context in CONTEXTS:
            progress.update(stage="build_input", context=context)
            inputs[context] = spike_common.build_input(tokenizer, context, device=device)
            progress.update(stage="reference_tokens")
            references[context] = spike_common.reference_tokens(
                model, inputs[context], REFERENCE_STEPS
            )
            stream.synchronize()

        progress.update(stage="static_decoder", context=None)
        decoder = StaticDecoder(model, initial, max_len=MAX_LEN, history_cap=HISTORY_CAP)
        decoder._attention_forward = grouped_decode_attention
        progress.update(stage="capture")
        graph = decoder.capture()
        result["capture_completed"] = True

        for context in CONTEXTS:
            # 最初の prefill でキャプチャが変更した状態も初期化する。
            progress.update(stage="prefill_match", context=context)
            decoder.prefill(inputs[context], REFERENCE_STEPS)
            progress.update(stage="replay_match")
            for _ in range(REFERENCE_STEPS - 1):
                graph.replay()
            stream.synchronize()

            progress.update(stage="check_match")
            state = read_state(decoder, context, REFERENCE_STEPS - 1)
            result["cases"][str(context)] = state
            state["replay_ok"] = state_advanced(state)
            if not state["replay_ok"]:
                failures.append({**progress, "reason": "Unexpected position or head cursor"})
            if state["head_overflow"] > initial._CAP:
                failures.append({
                    **progress,
                    "reason": "Head overflow exceeds capacity",
                    "head_overflow": state["head_overflow"],
                })

            actual = decoder.tokens(REFERENCE_STEPS).cpu()[0].tolist()
            expected = references[context].cpu()[0].tolist()
            if actual != expected:
                first = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
                failures.append({
                    **progress,
                    "reason": "Token mismatch",
                    "token_index": first,
                    "expected_token": expected[first],
                    "actual_token": actual[first],
                })
            result[f"match_ctx{context}"] = (
                state["replay_ok"] and state["head_overflow"] <= initial._CAP and actual == expected
            )

        result["capture_ok"] = all(case["replay_ok"] for case in result["cases"].values())

        progress.update(stage="initialize_events", context=TIMING_CONTEXT)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(TIMED_REPLAYS + 1)]
        for event in events:
            event.record(stream)

        progress.update(stage="prefill_timing")
        decoder.prefill(inputs[TIMING_CONTEXT], HISTORY_CAP)
        progress.update(stage="warmup")
        for _ in range(WARMUP_REPLAYS):
            graph.replay()

        progress.update(stage="timed_replay")
        events[0].record(stream)
        for event in events[1:]:
            graph.replay()
            event.record(stream)
        stream.synchronize()

        progress.update(stage="check_timing")
        state = read_state(decoder, TIMING_CONTEXT, WARMUP_REPLAYS + TIMED_REPLAYS)
        result["timing_state"] = state
        if not state_advanced(state):
            failures.append({**progress, "reason": "Unexpected position or head cursor"})
        if state["head_overflow"] > initial._CAP:
            failures.append({
                **progress,
                "reason": "Head overflow exceeds capacity",
                "head_overflow": state["head_overflow"],
            })
        if not state_advanced(state) or state["head_overflow"] > initial._CAP:
            return

        intervals = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
        median = spike_common.median(intervals)
        if not math.isfinite(median) or median <= 0:
            failures.append({**progress, "reason": f"Invalid median: {median!r}"})
            return
        result["step_ms_median"] = median
        if median > TIME_LIMIT_MS:
            failures.append({**progress, "reason": f"Median exceeds {TIME_LIMIT_MS:.2f} ms"})


def main():
    result = {
        "capture_ok": False,
        "match_ctx512": False,
        "match_ctx4096": False,
        "step_ms_median": None,
        "capture_completed": False,
        "meta": {
            "model_revision": spike_common.EXPECTED_REVISION,
            "max_len": MAX_LEN,
            "history_cap": HISTORY_CAP,
            "static_attention": "Masked SDPA (MATH) with single-token queries grouped by shared KV head",
            "reference_steps": REFERENCE_STEPS,
            "match_replays": REFERENCE_STEPS - 1,
            "contexts": CONTEXTS,
            "eos_token_id": None,
            "timing_context": TIMING_CONTEXT,
            "warmup_replays": WARMUP_REPLAYS,
            "timed_replays": TIMED_REPLAYS,
            "timing_events": TIMED_REPLAYS + 1,
            "timing_method": "Median of adjacent external CUDA event intervals on the replay stream",
            "step_ms_limit": TIME_LIMIT_MS,
            "token_index_base": 0,
        },
        "cases": {},
        "timing_state": None,
        "failures": [],
    }
    progress = {"stage": "load_initial", "context": None}
    try:
        run(result, progress)
    except (Exception, KeyboardInterrupt) as exc:
        result["failures"].append({
            **progress,
            "exception_type": type(exc).__name__,
            "message": str(exc),
        })
    finally:
        report = spike_common.TASK_DIR / "SPIKE.json"
        report.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")

    for failure in result["failures"]:
        print(json.dumps(failure, ensure_ascii=False), file=sys.stderr)
    median = result["step_ms_median"]
    passed = (
        result["capture_ok"] and result["match_ctx512"] and result["match_ctx4096"]
        and median is not None and math.isfinite(median) and 0 < median <= TIME_LIMIT_MS
    )
    if passed:
        print(f"PASS: exact token matches for both contexts, median {median:.6f} ms")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
