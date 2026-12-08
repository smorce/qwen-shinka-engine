# Phase 3 ベースライン計測と検証

計測対象はコミット `73d8d395a039` の `initial.py`。RTX 4090（24,564 MiB、ドライバー 528.24）、WSL2、Python 3.12.3、PyTorch 2.7.1+cu118、Transformers 5.9.0、Triton 3.3.1 で実行した。公式ローダーで Qwen/Qwen3.5-0.8B の `2fc06364715b967f1860aea9cf38778875588b17` を BF16 で読み込み、TF32 は無効。DeltaNet は Transformers の PyTorch 実装を使用した。

## 公式評価と判定

無改変の `evaluate.py` はホールドアウト4件（入力187、187、197、198トークン）を各64トークン生成した。各件で EOS 未指定、速度区間は `return_logits=False` で、4件の一巡をウォームアップした後に3回計測する。速度は 146.538、146.244、147.367 tok/s、内部中央値は **146.537831 tok/s**（**6.824 ms/実生成トークン**、平均 **436.747 ms/呼び出し**）。終了コード0、`correct=true`、一致率100%、ppl比1.0、ピーク確保量1962.44 MiB。プロセスの壁時計は **29.78秒**。

`verify_phase3.py` は評価用ディレクトリの `initial.py` を候補として読み込み、同ディレクトリの評価器と両プロンプトを原本とバイト単位で照合する。公式評価は独立した3子プロセスで実行し、元の `initial.py` とホールドアウトを複製した一時参照を使う。もう1子プロセスで原本の `check_lifecycle` と `check_fallbacks` を候補に適用する。全子プロセスを含む時間予算は600秒。各公式子の終了コード0、`correct=true`、一致率1.0、有限の正の速度、速度中央値の閾値達成、ライフサイクルとフォールバックの合格を要求する。

原本を `BB_MIN_TOKS=160` で検証した。公式子 30.44、29.29、30.34 秒のすべてが終了コード0、`correct=true`、トークン一致率100%で、各速度中央値は 146.174、146.249、146.285 tok/s。3中央値の中央値は **146.249 tok/s**。EOS・フォールバック子は終了コード0（15.31秒）。正しさ合格、速度未達のため CLI の終了コードは **1**。CLI 全体の壁時計は **105.38秒**で10分以内。

途中EOSは ID 11、2生成・1再生・返却幅8。即時EOSは ID 18632、1生成・0再生・返却幅8。位置、パディング、グラフ再利用、履歴拡張、コンテキスト上限と head overflow のフォールバックは既存アサーションで確認した。`BB_MIN_TOKS=nan` と変更されたプロンプトは終了コード1となり、いずれも候補ハッシュと失敗理由を証跡に保存した。

## 診断計測

文脈512は `build_input(tokenizer, 512)` で作り、要求生成数を256に固定した。EOS 指定には、EOS なしの生成列で初めて65番目に出現した ID 357 を指定した。別に公式ホールドアウトと同じ入力・生成数の速度経路を、診断ドライバのウォーム済みモデルで測った。この経路の履歴容量は256。各条件で1巡ウォームアップし、グループの直前と直後に同期した。各モードは3反復、反復ごとに対になる値を保存し、偶数回は測定順を反転した。速度の主値はフック無しの `plain`。

| 条件 | 実生成/呼び出し | 返却幅 | 再生/呼び出し | 壁時計 ms/呼び出し | ms/実生成トークン |
| --- | ---: | ---: | ---: | ---: | ---: |
| 文脈512、EOS 未指定 | 256 | 256 | 255 | 1459.115 | 5.700 |
| 文脈512、EOS 指定 | 65 | 256 | 64 | 458.927 | 7.060 |
| ホールドアウト速度経路、EOS 未指定 | 64 | 64 | 63 | 435.562 | 6.806 |

`trace` の中央値は下表のとおり。ホールドアウト列は4件合計、文脈512列は1件。CUDA Event は同一ストリーム上の区間を測るため、ホストからの投入待ちを含み得る。ホストの再生値は `graph.replay()` の呼び出し時間の総和。

| 区間（ms） | 512 EOS 無 Event / ホスト | 512 EOS 有 Event / ホスト | ホールドアウト Event / ホスト |
| --- | ---: | ---: | ---: |
| 段取り | 0.084 / 0.097 | 0.076 / 0.095 | 0.396 / 0.404 |
| eager prefill | 121.555 / 121.500 | 116.148 / 116.097 | 413.465 / 413.292 |
| KV・再帰状態の転送から初回選別まで | 1.276 / 0.943 | 1.037 / 0.669 | 4.298 / 2.838 |
| うち転送と初回選別前の準備 | 0.663 / 0.642 | 0.459 / 0.451 | 1.994 / 1.947 |
| うち初回選別 | 0.610 / 0.285 | 0.578 / 0.210 | 2.313 / 0.856 |
| グラフ再生区間 | 1340.121 / 1284.877 | 342.780 / 23.191 | 1328.636 / 1148.487 |
| グラフ再生1回ずつの Event 区間合計 | 1339.705 / — | 337.874 / — | 1328.233 / — |
| 返却コピーと EOS パディング | 0.189 / 0.285 | 0.165 / 0.160 | 0.738 / 0.964 |
| 返却後の同期 | — / 0.038 | — / 0.027 | — / 0.034 |
| 未配賦残差 | 0.314 | 0.251 | 0.860 |

残差は各反復の壁時計から段取り、prefill、転送から初回選別、最初から最後の再生、返却コピーの互いに重複しない Event 区間を引いた値。再生区間と再生1回ずつの Event 合計は選択的に使う。EOS 有ではその差が約4.9 msあり、再生の間に入るホスト待ちや投入間隔を含む。`.item()` のホスト時間は別に記録し、Event 区間との加算を避けた。

初回の生成8では呼び出し全体が1673.45 ms、head 作成1102.05 ms、静的状態作成3.81 ms、容量確保とグラフ準備393.95 ms（うちキャプチャ開始から終了58.74 ms）。生成256への初回拡張は容量8→256、確保と準備235.80 ms（うちキャプチャ開始から終了17.62 ms）。ウォーム済みの全反復で再キャプチャは0回。

### 読み戻しと計測フック

`item_only` は読み戻しの計数と壁時計だけを追加し、`trace_wait` は `trace` と同じフックに加えて各 `.item()` の直前に同一ストリームの Event 完了を待つ。GPU 完了待ちが元の `.item()` に含まれる量は、各反復の `trace` から `trace_wait` の `.item()` 時間を引いて推定した。

| 条件と読み戻し | 回数/呼び出し | 通常の待ち ms | Event 先行待ち ms | 準備済みの `.item()` ms | 通常と準備済みの対差 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 EOS 無、EOS | 0 | 0 | 0 | 0 | 0 |
| 512 EOS 無、overflow | 1 | 42.103 | 41.974 | 0.109 | 41.998 |
| 512 EOS 有、EOS | 65 | 317.178 | 315.530 | 2.390 | 314.819 |
| 512 EOS 有、overflow | 1 | 0.034 | 0.001 | 0.022 | 0.016 |
| ホールドアウト4件、EOS | 0 | 0 | 0 | 0 | 0 |
| ホールドアウト4件、overflow | 1 | 168.853 | 168.556 | 0.502 | 168.333 |

対差から先行待ちを引いた中央値は、512 EOS 無の overflow で +0.028 ms、512 EOS 有の EOS で −0.829 ms、ホールドアウトの overflow で −0.223 ms。`item_only − plain` の対差は順に +0.895、+0.808、+4.449 ms、`trace − plain` は +7.617、+0.978、−0.030 ms。反復間の変動を含む差分で、負の値もそのまま保存した。公式評価器そのものにも別途計数フックを入れ、ウォーム済み速度計測 3巡・12呼び出しのすべてで EOS 読み戻し0回、overflow 読み戻しが63再生の後に1回であることを確認した。計数付き評価は 29.58秒、診断ドライバは 59.12秒。計数付き評価の速度中央値 144.965 tok/s はフック付きの参考値。公式単独評価、診断、公式計数、最終 CLI 検証の壁時計合計は 223.86秒。

### 優先施策

`SPIKE.json` の **5.225 ms** は文脈512、30回の再生ウォームアップ後の256再生を Event で測った旧グラフの1再生中央値。公式の **6.824 ms/実生成トークン** は入力187〜198の4件に対する64生成で、各件の eager prefill と初回選別、63再生、呼び出しと返却、全件終了後の同期を含む。ホールドアウト診断の Event 内訳では、再生が **5.190 ms/実生成トークン**、prefill が **1.615 ms/実生成トークン**。再生時間と、生成1トークン当たりに均した呼び出し全体の費用の差を説明できる。

1. 再生本体を優先する。ホールドアウト診断の1328.6 msは4件の壁時計の約76%で、1再生は約5.27 ms。160 tok/s の予算は4件で1600 ms。公式基準から必要な約147 msを再生だけで回収するなら、252再生で1回あたり約0.58 msを削減する。
2. eager prefill を次の対象とする。約413.5 msは全体の約24%。prefill だけで同じ差を埋めるには約36%の短縮が必要になる。
3. 公式の速度改善では状態転送と初回選別、返却コピー、読み戻し単体の優先度を下げる。転送から初回選別までは4件で4.3 ms、返却コピーは0.74 ms。overflow 読み戻しは先行 GPU 処理の完了後で4件合計0.50 ms。EOS 指定時の逐次待ちは測定上大きいが、公式速度条件の EOS 読み戻しは0回だった。

## 再実行

以下を作業コピーのルートから実行する。後掲の2つの Python ブロックはそれぞれ `$profile2_tmp/profile_driver.py` と `$profile2_tmp/trace_official.py` に保存する。

```bash
profile2_tmp=$(mktemp -d /tmp/qwen-profile2.XXXXXX)
profile2_venv=/home/smorce/agent-manager-projects/qwen-shinka-engine/task/qwen/.venv
profile2_task="$PWD/task/qwen_backbone"
mkdir -p "$profile2_tmp/reference/.venv" "$profile2_tmp/official" "$profile2_tmp/official-counts"
cp "$profile2_task/initial.py" "$profile2_task/prompts_holdout.json" "$profile2_tmp/reference/"
ln -s "$profile2_venv/hf-home" "$profile2_tmp/reference/.venv/hf-home"

"$profile2_venv/bin/python" -Bu -c 'import runpy,sys; sys.prefix=sys.argv.pop(1); runpy.run_path(sys.argv.pop(1),run_name="__main__")' \
  "$profile2_tmp/reference/.venv" "$profile2_task/evaluate.py" \
  --program_path "$profile2_task/initial.py" --results_dir "$profile2_tmp/official" \
  >"$profile2_tmp/official/stdout.log" 2>"$profile2_tmp/official/stderr.log"
"$profile2_venv/bin/python" -Bu "$profile2_tmp/profile_driver.py" "$profile2_task" "$profile2_tmp/diagnostic.json" \
  >"$profile2_tmp/profile-stdout.log" 2>"$profile2_tmp/profile-stderr.log"
"$profile2_venv/bin/python" -Bu "$profile2_tmp/trace_official.py" \
  "$profile2_tmp/reference/.venv" "$profile2_task" "$profile2_tmp/official-counts" \
  >"$profile2_tmp/official-counts/stdout.log" 2>"$profile2_tmp/official-counts/stderr.log"

BB_MIN_TOKS=160 BB_PHASE3_EVIDENCE_DIR="$profile2_tmp" \
  "$profile2_venv/bin/python" -EBu "$profile2_task/scripts/verify_phase3.py" "$profile2_task"
```

候補検証のCLIは `verify_phase3.py <評価用ディレクトリ>`。上記の最後の `"$profile2_task"` を候補ディレクトリに差し替える。証跡保存先はコマンドの標準出力に表示され、`BB_PHASE3_EVIDENCE_DIR` 未指定時は `mkdtemp` が一意の保存先を確保する。各回の JSON と標準出力・標準エラー、EOS・フォールバックログ、候補 SHA-256、閾値と判定はその配下に残る。今回の証跡パスと各反復の値は `PROFILE2.json` に記録した。

### プロファイル用ドライバ

```python
"""原本の静的デコードを一時フックで計測する。"""

from contextlib import ExitStack, nullcontext
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

task, target = map(Path, sys.argv[1:])
sys.path.insert(0, str(task / "scripts"))
from spike_common import build_input, load_initial, load_model

initial = load_initial()
torch = initial.torch
REPEATS = 3
MODES = ("plain", "item_only", "trace", "trace_wait")
GPU_SECTIONS = (
    "setup", "prefill", "stage", "transfer", "first_select", "replay_span", "return_copy",
)
KINDS = ("eos", "overflow")


def ms(start):
    return (perf_counter_ns() - start) / 1e6


class Sample:
    def __init__(self, steps):
        # Event の初回 CUDA 確保を計測前に済ませる。
        self.events = {name: [None, None] for name in GPU_SECTIONS}
        self.replay_events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(steps - 1)
        ]
        self.boundaries = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        self.ready = torch.cuda.Event()
        for pair in self.replay_events:
            for event in pair:
                event.record()
        for event in (*self.boundaries, self.ready):
            event.record()

    def reset(self, mode, steps, generated):
        self.mode = mode
        self.traced = mode in ("trace", "trace_wait")
        self.steps = steps
        self.generated = generated
        self.state = None
        self.replays = 0
        self.host = {}
        self.items = {kind: [] for kind in KINDS}
        self.stage_active = False
        self.events = {name: [None, None] for name in GPU_SECTIONS}
        self.boundary_index = 0

    def boundary(self, *destinations):
        event = self.boundaries[self.boundary_index]
        self.boundary_index += 1
        event.record()
        for section, end in destinations:
            self.events[section][end] = event

    def result(self):
        item_data = {
            kind: {
                "count": len(values),
                "item_host_ms": sum(value["item_host_ms"] for value in values),
                "prewait_host_ms": sum(value["prewait_host_ms"] for value in values),
                "reads": values,
            }
            for kind, values in self.items.items()
        } if self.mode != "plain" else None
        gpu = None
        if self.traced:
            gpu = {
                name: start.elapsed_time(end) if start is not None else 0.0
                for name, (start, end) in self.events.items()
            }
            gpu["replay_events_sum"] = sum(
                start.elapsed_time(end) for start, end in self.replay_events[:self.replays]
            )
        return {"host_ms": self.host, "cuda_event_ms": gpu, "readbacks": item_data}


class Hooks:
    sample = None

    def install(self, mode):
        if mode == "plain":
            return nullcontext()
        stack = ExitStack()
        self.wrap(stack, initial, "_static_for", self.static_for)
        self.wrap(stack, torch.Tensor, "item", self.item)
        if mode in ("trace", "trace_wait"):
            self.wrap(stack, initial, "_head_for", self.head_for)
            self.wrap(stack, initial._StaticDecoder, "__init__", self.state_init)
            self.wrap(stack, initial._StaticDecoder, "ensure_capacity", self.capacity)
            self.wrap(stack, type(self.model.model), "forward", self.prefill)
            self.wrap(stack, initial._StaticDecoder, "stage_prefill", self.stage)
            self.wrap(stack, initial._Screen, "launch", self.select)
            self.wrap(stack, torch.cuda.CUDAGraph, "replay", self.replay)
            self.wrap(stack, torch.cuda.CUDAGraph, "capture_begin", self.capture_begin)
            self.wrap(stack, torch.cuda.CUDAGraph, "capture_end", self.capture_end)
        return stack

    def wrap(self, stack, obj, name, hook):
        original = getattr(obj, name)

        def wrapped(*args, **kwargs):
            if self.sample is None:
                return original(*args, **kwargs)
            return hook(self.sample, original, *args, **kwargs)

        stack.enter_context(patch.object(obj, name, wrapped))

    def host_timed(self, sample, name, original, *args, **kwargs):
        stamp = perf_counter_ns()
        result = original(*args, **kwargs)
        sample.host[name] = ms(stamp)
        return result

    def static_for(self, sample, original, *args):
        sample.state = original(*args)
        return sample.state

    def head_for(self, sample, original, *args):
        return self.host_timed(sample, "head_lookup_or_create", original, *args)

    def state_init(self, sample, original, *args):
        return self.host_timed(sample, "static_state_create", original, *args)

    def capacity(self, sample, original, state, steps):
        sample.host["capture_count"] = int(state.graph is None or steps > state.history.numel())
        sample.host["capacity_before"] = 0 if state.history is None else state.history.numel()
        self.host_timed(sample, "ensure_capacity", original, state, steps)
        sample.host["capacity_after"] = state.history.numel()

    def capture_begin(self, sample, original, *args, **kwargs):
        sample.capture_start = perf_counter_ns()
        return original(*args, **kwargs)

    def capture_end(self, sample, original, *args, **kwargs):
        result = original(*args, **kwargs)
        sample.host["capture_begin_to_end"] = ms(sample.capture_start)
        return result

    def prefill(self, sample, original, *args, **kwargs):
        sample.host["setup"] = ms(sample.start)
        sample.boundary(("setup", 1), ("prefill", 0))
        result = self.host_timed(sample, "prefill", original, *args, **kwargs)
        sample.boundary(("prefill", 1))
        return result

    def stage(self, sample, original, *args):
        sample.stage_active = True
        sample.stage_start = perf_counter_ns()
        sample.boundary(("stage", 0), ("transfer", 0))
        self.host_timed(sample, "stage", original, *args)
        sample.boundary(("stage", 1), ("first_select", 1))
        sample.stage_active = False

    def select(self, sample, original, *args):
        if not sample.stage_active:
            return original(*args)
        sample.host["transfer"] = ms(sample.stage_start)
        sample.boundary(("transfer", 1), ("first_select", 0))
        return self.host_timed(sample, "first_select", original, *args)

    def replay(self, sample, original, graph):
        index = sample.replays
        assert index < sample.generated - 1, "Unexpected graph replay"
        start, end = sample.replay_events[index]
        start.record()
        stamp = perf_counter_ns()
        result = original(graph)
        duration = ms(stamp)
        end.record()
        if index == 0:
            sample.events["replay_span"][0] = start
        sample.events["replay_span"][1] = end
        sample.replays += 1
        sample.host["replay_submit"] = sample.host.get("replay_submit", 0) + duration
        return result

    def item(self, sample, original, tensor, *args, **kwargs):
        state = sample.state
        if state is None or (tensor is not state.head.output and tensor is not state.head.overflow):
            raise AssertionError("Unexpected Tensor.item call")
        kind = "eos" if tensor is state.head.output else "overflow"
        prewait = 0.0
        if sample.mode == "trace_wait":
            sample.ready.record()
            stamp = perf_counter_ns()
            sample.ready.synchronize()
            prewait = ms(stamp)
        stamp = perf_counter_ns()
        value = original(tensor, *args, **kwargs)
        duration = ms(stamp)
        sample.items[kind].append({
            "value": value, "item_host_ms": duration, "prewait_host_ms": prewait,
            "completed_replay_submissions": sample.replays if sample.traced else None,
        })
        if kind == "overflow" and sample.traced:
            sample.return_start = perf_counter_ns()
            sample.boundary(("return_copy", 0))
        return value


def profile_group(hooks, bank, cases, steps, eos, generated, mode, expected=None):
    device = hooks.model.lm_head.weight.device
    inputs = [ids.clone() for ids in cases]
    outputs = []
    samples = bank[:len(inputs)]
    with hooks.install(mode):
        torch.cuda.synchronize(device)
        group_start = perf_counter_ns()
        for sample, ids in zip(samples, inputs, strict=True):
            sample.reset(mode, steps, generated)
            hooks.sample = sample if mode != "plain" else None
            sample.start = perf_counter_ns()
            if sample.traced:
                sample.boundary(("setup", 0))
            result = initial.decode_greedy(
                hooks.model, ids, steps, eos_token_id=eos, return_logits=False
            )
            finished = perf_counter_ns()
            if sample.traced:
                sample.host["return_copy"] = (finished - sample.return_start) / 1e6
                sample.boundary(("return_copy", 1))
            sample.host["call"] = (finished - sample.start) / 1e6
            hooks.sample = None
            outputs.append(result)
        sync_start = perf_counter_ns()
        torch.cuda.synchronize(device)
        wall = ms(group_start)
        final_sync = ms(sync_start)

    rows = []
    for index, (sample, result, ids) in enumerate(zip(samples, outputs, inputs, strict=True)):
        # 各呼び出しのカーソルは次の呼び出しで上書きされる。全件の再生数はフックでも確認する。
        if index == len(samples) - 1:
            stream = torch.cuda.current_stream(device)
            state = hooks.model._qwen_backbone_static[(stream.device, stream.cuda_stream)]
            assert state.head.cursor.item() == generated, "Unexpected generated length"
            assert state.pos_buf.item() == ids.shape[1] + generated - 1, "Unexpected final position"
        assert result.shape == (1, steps), "Unexpected return width"
        if expected is not None:
            assert torch.equal(result, expected[index]), "Output changed during measurement"
        if sample.mode != "plain":
            assert len(sample.items["eos"]) == (generated if eos is not None else 0)
            assert len(sample.items["overflow"]) == 1
            assert sample.items["overflow"][0]["value"] <= initial._CAP
        if sample.traced:
            assert sample.replays == generated - 1
            assert sample.items["overflow"][0]["completed_replay_submissions"] == sample.replays
            if eos is not None:
                assert sample.items["eos"][-1]["value"] == eos
                assert [read["completed_replay_submissions"] for read in sample.items["eos"]] == list(range(generated))
        rows.append(sample.result())

    # trace の replay_span は EOS 待ちによる隙間も含む。重複する細区間と .item() は控除しない。
    gpu_names = ("setup", "prefill", "stage", "replay_span", "return_copy")
    allocated = sum(row["cuda_event_ms"][name] for row in rows for name in gpu_names) if samples[0].traced else None
    return {
        "wall_ms": wall, "final_sync_ms": final_sync,
        "ms_per_call": wall / len(inputs), "ms_per_generated_token": wall / (len(inputs) * generated),
        "unallocated_residual_ms": wall - allocated if allocated is not None else None,
        "calls": rows,
    }, outputs


def group_values(group):
    values = {key: value for key, value in group.items() if key != "calls" and value is not None}
    for section in ("host_ms", "cuda_event_ms"):
        measurements = [row[section] for row in group["calls"] if row[section] is not None]
        for name in set().union(*measurements):
            values[f"{section}.{name}"] = sum(row.get(name, 0) for row in measurements)
    for kind in KINDS:
        for key in ("count", "item_host_ms", "prewait_host_ms"):
            if group["calls"][0]["readbacks"] is not None:
                values[f"readback.{kind}.{key}"] = sum(
                    row["readbacks"][kind][key] for row in group["calls"]
                )
    return values


def medians(rows):
    return {key: median(row[key] for row in rows) for key in sorted(rows[0])}


def run_cases(hooks, bank, inputs, steps, eos, generated, expected=None):
    _, expected = profile_group(hooks, bank, inputs, steps, eos, generated, "plain", expected)
    repetitions = {mode: [] for mode in MODES}
    paired = []
    for index in range(REPEATS):
        ordered = MODES if index % 2 == 0 else tuple(reversed(MODES))
        for mode in ordered:
            group, _ = profile_group(hooks, bank, inputs, steps, eos, generated, mode, expected)
            repetitions[mode].append(group)
        plain, items, trace, wait = (group_values(repetitions[mode][-1]) for mode in MODES)
        pair = {
            "item_hook_minus_plain_wall_ms": items["wall_ms"] - plain["wall_ms"],
            "trace_minus_plain_wall_ms": trace["wall_ms"] - plain["wall_ms"],
            "prewait_minus_trace_wall_ms": wait["wall_ms"] - trace["wall_ms"],
        }
        for kind in KINDS:
            item_key = f"readback.{kind}.item_host_ms"
            wait_key = f"readback.{kind}.prewait_host_ms"
            pair[f"{kind}_trace_item_minus_ready_item_ms"] = trace[item_key] - wait[item_key]
            pair[f"{kind}_removed_item_wait_minus_measured_prewait_ms"] = (
                trace[item_key] - wait[item_key] - wait[wait_key]
            )
        paired.append(pair)
    return {
        "contexts": [ids.shape[1] for ids in inputs], "requested": steps, "eos_token_id": eos,
        "actual_generated_per_call": generated, "return_width": steps, "replays_per_call": generated - 1,
        "repetitions": repetitions, "medians": {
            mode: medians([group_values(row) for row in repetitions[mode]]) for mode in MODES
        },
        "paired_repetitions": paired, "paired_medians": medians(paired),
    }


def main():
    started = perf_counter_ns()
    hooks = Hooks()
    hooks.model, tokenizer = load_model()
    device = hooks.model.lm_head.weight.device
    torch.cuda.synchronize(device)
    bank = [Sample(256) for _ in range(4)]
    ids = build_input(tokenizer, 512)
    cold, _ = profile_group(hooks, bank, [ids], 8, None, 8, "trace")
    growth, natural_outputs = profile_group(hooks, bank, [ids], 256, None, 256, "trace")
    natural = natural_outputs[0]
    sequence = natural[0].tolist()
    first = sorted(sequence.index(token) for token in set(sequence))
    stop = next((i for i in first if i >= 64), first[-1])
    assert 0 < stop < 255, "Could not select a middle EOS"
    eos = sequence[stop]
    padded = natural.clone()
    padded[:, stop + 1:].fill_(eos)
    holdout = json.loads((task / "prompts_holdout.json").read_text())
    inputs = [
        tokenizer(prompt["text"], return_tensors="pt").input_ids.to(device)
        for prompt in holdout["prompts"]
    ]
    result = {
        "environment": {
            "timestamp": datetime.now().astimezone().isoformat(),
            "platform": platform.platform(), "python": platform.python_version(),
            "python_executable": sys.executable, "torch": torch.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "gpu_driver_and_vram": subprocess.check_output(
                ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=driver_version,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip(),
            "transformers": __import__("transformers").__version__, "triton": initial.triton.__version__,
            "model_id": initial.MODEL_ID, "model_revision": initial.MODEL_REVISION,
            "precision": str(hooks.model.lm_head.weight.dtype),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "initial_sha256": hashlib.sha256((task / "initial.py").read_bytes()).hexdigest(),
        },
        "conditions": {
            "inference_mode": True, "return_logits": False, "warmup_groups_per_condition": 1,
            "whole_group_cuda_synchronization_before_and_after": True, "repeats_per_mode": REPEATS,
            "evolve_input": "spike_common.build_input(tokenizer, 512)",
            "holdout_input": "evaluate.py tokenization and order; same model reused",
            "first_eos_position_zero_based": stop, "first_eos_position_one_based": stop + 1,
            "modes": {
                "plain": "No hooks or CUDA Events within decode.",
                "item_only": "Readback host timing and identification; no CUDA Events within decode.",
                "trace": "Host and CUDA Event section timing, ordinary item synchronization.",
                "trace_wait": "Trace with Event.synchronize directly before each item.",
            },
        },
        "cold_first_state_and_capture": cold,
        "history_growth_and_recapture": growth,
        "evolve_no_eos": run_cases(hooks, bank, [ids], 256, None, 256, [natural]),
        "evolve_middle_eos": run_cases(hooks, bank, [ids], 256, eos, stop + 1, [padded]),
        "holdout_speed_path": run_cases(hooks, bank, inputs, holdout["max_new_tokens"], None, holdout["max_new_tokens"]),
    }
    result["wall_s"] = ms(started) / 1000
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


with torch.inference_mode():
    main()
```

### 公式評価器の読み戻し確認用ドライバ

```python
"""無改変の公式評価器の速度経路で EOS と overflow の位置を数える。"""

from inspect import unwrap
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

prefix, task, results = map(Path, sys.argv[1:])
sys.prefix = str(prefix)
evaluator = runpy.run_path(str(task / "evaluate.py"))
scope = evaluator["main"].__globals__
torch = scope["torch"]
original_load = scope["_load_decode"]
calls = []


def load_with_counters(*args):
    decode = original_load(*args)
    original_item = torch.Tensor.item
    original_replay = torch.cuda.CUDAGraph.replay
    candidate_scope = unwrap(decode).__globals__
    original_static_for = candidate_scope["_static_for"]

    def wrapped(model, ids, steps, eos_token_id, return_logits):
        if return_logits:
            return decode(model, ids, steps, eos_token_id, return_logits)

        state = None
        replays = 0
        eos = []
        overflow = []

        def static_for(*args):
            nonlocal state
            state = original_static_for(*args)
            return state

        def replay(graph):
            nonlocal replays
            result = original_replay(graph)
            replays += 1
            return result

        def item(tensor, *args, **kwargs):
            if state is not None:
                if tensor is state.head.output:
                    eos.append(replays)
                if tensor is state.head.overflow:
                    overflow.append(replays)
            return original_item(tensor, *args, **kwargs)

        with (
            patch.dict(candidate_scope, _static_for=static_for),
            patch.object(torch.Tensor, "item", item),
            patch.object(torch.cuda.CUDAGraph, "replay", replay),
        ):
            output = decode(model, ids, steps, eos_token_id, return_logits)
        assert eos_token_id is None and not eos, "Unexpected EOS readback"
        assert replays == steps - 1 and overflow == [steps - 1], "Unexpected overflow readback"
        calls.append({
            "input_tokens": ids.shape[1], "returned": output.shape[1], "replays": replays,
            "eos_after_replays": eos, "overflow_after_replays": overflow,
        })
        return output

    return wrapped


with patch.dict(scope, _load_decode=load_with_counters):
    evaluator["main"](task / "initial.py", results)
correct = json.loads((results / "correct.json").read_text())
assert correct["correct"] is True, correct["error"]
holdout = json.loads((task / "prompts_holdout.json").read_text())
count = len(holdout["prompts"])
assert len(calls) == count * (2 + evaluator["TIMED_RUNS"]), "Unexpected official speed-call count"
groups = [calls[i:i + count] for i in range(0, len(calls), count)]
data = {"accuracy_speed_pass": groups[0], "warmup": groups[1], "timed_runs": groups[2:]}
(results / "readbacks.json").write_text(json.dumps(data, indent=2) + "\n")
```
