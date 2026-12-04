"""SGLang ベースライン計測（Qwen/Qwen3.5-0.8B テキストのみ）。条件は bench_hf.py / common.py と同じ。

使い方（task/baseline/sglang/.venv-sglang の python で）:
    sglang/.venv-sglang/bin/python sglang/bench_sglang.py
親プロセスが事前の nvidia-smi 記録・環境記録を sglang/raw.log に書き、認証なし・オフラインの環境で子プロセス
（--child）を起動して出力を raw.log に流し込み、最後に EXIT=<終了コード> を追記する。
子が results.json を書かずに終了した場合は、親が status=failed と理由（raw.log 末尾）を results.json に書く。
計測中の nvidia-smi 生出力（compute-apps）は <出力先>/nvidia_smi.log へ逐次追記・flush する。
出力先は既定で sglang/、--out-dir で変更できる。
既存の raw.log・results.json・nvidia_smi.log は消さずに sglang/attempts/<時刻>-<pid>-<連番>/ へ退避する。

VRAM ピーク: bench_hf.py と同じく、推論を実際に行うスケジューラ（GPU）プロセスで、ウォームアップ直後に
torch.cuda.synchronize() → reset_peak_memory_stats() を行い、計測区間の max_memory_allocated / max_memory_reserved を取る
（スケジューラは spawn で起動され本スクリプトを __mp_main__ として読み込むので、そこで Scheduler に RPC 用メソッドを足し、
Engine.collective_rpc で呼ぶ。インストール済みパッケージは変更しない）。

SGLang 内部の nvidia-smi 呼び出し（get_nvgpu_memory_capacity 等）は "nvidia-smi" を PATH から探すため、
子プロセスの PATH の先頭に common.NVIDIA_SMI の絶対パスのディレクトリ（/usr/lib/wsl/lib）を入れる。

計測方法: sglang.Engine（オフライン API、既定のエンジン構成）にトークン ID 列を直接渡し、stream=True で出力を受け取る。
TTFT = generate 呼び出し直前〜1 トークン目を含むチャンクを受け取った時刻、total = 〜最終チャンクを受け取った時刻。
greedy（temperature=0）、ignore_eos=True（EOS で止めないだけで EOS のロジットは変えない。min_new_tokens は使わない）、
プレフィックスキャッシュ（RadixAttention）は無効（同一プロンプトを繰り返すため、有効だと 2 回目以降の prefill が省略される）。
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

ENGINE = "sglang"
OUT_DIR = HERE
HF_HOME = HERE / ".venv-sglang" / "hf-home"
MAX_MODEL_LEN = max(C.CONTEXT_LENGTHS) + C.MAX_NEW_TOKENS


def _install_scheduler_peak_rpc() -> None:
    """スケジューラプロセス（spawn、本スクリプトを __mp_main__ として import）で Scheduler に RPC 用メソッドを足す。"""
    from sglang.srt.managers.scheduler import Scheduler

    def bench_reset_peak(self, path: str):
        import torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        Path(path).write_text(json.dumps({"pid": os.getpid(), "device": torch.cuda.current_device()}), encoding="utf-8")

    def bench_write_peak(self, path: str):
        import torch
        torch.cuda.synchronize()
        Path(path).write_text(json.dumps({
            "pid": os.getpid(), "device": torch.cuda.current_device(),
            "max_memory_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "max_memory_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }), encoding="utf-8")

    Scheduler.bench_reset_peak = bench_reset_peak
    Scheduler.bench_write_peak = bench_write_peak


if __name__ == "__mp_main__":
    try:
        _install_scheduler_peak_rpc()
    except Exception as e:  # スケジューラ以外の spawn 子でも読まれる。失敗しても計測側の RPC で検出される
        print(f"[bench_sglang __mp_main__ pid={os.getpid()}] scheduler peak RPC not installed: {e!r}", flush=True)


def child(results_path: Path, smi_log: Path) -> None:
    import torch
    import transformers
    import sglang
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, local_files_only=True))
    print(f"revision requested={C.MODEL_REVISION} resolved_snapshot={snap}", flush=True)
    assert snap.name == C.MODEL_REVISION, (snap, C.MODEL_REVISION)

    engine_kwargs = dict(
        model_path=str(snap), tokenizer_path=str(snap), dtype=C.DTYPE, random_seed=0,
        context_length=MAX_MODEL_LEN, max_running_requests=C.BATCH_SIZE,
        disable_radix_cache=True, log_level="info",
        # アテンション backend は既定（flashinfer）。triton への切り替えは追加試行として
        # BENCH_SGLANG_EXTRA_ENGINE_ARGS='{"attention_backend": "triton"}' で行った（sglang/attempts/ 参照）。
    )
    extra = json.loads(os.environ.get("BENCH_SGLANG_EXTRA_ENGINE_ARGS", "{}"))  # 回避策を試すときだけ使う（raw.log に記録）
    engine_kwargs.update(extra)
    print(f"engine args: {json.dumps(engine_kwargs)}", flush=True)
    # SGLang は起動時に CUDA_MODULE_LOADING を無条件に "AUTO" へ上書きする（engine._set_envs_and_config）。
    # ドライバ 528.24（CUDA 12.0）では AUTO=EAGER となり "named symbol not found" で失敗するため、
    # 上書き直後に親環境の値（LAZY）へ戻す（インストール済みパッケージは変更しない。sglang/attempts/ 参照）。
    import sglang.srt.entrypoints.engine as sgl_engine
    _orig_set_envs = sgl_engine._set_envs_and_config
    want_loading = os.environ.get("CUDA_MODULE_LOADING")

    def _set_envs_keep_lazy(*a, **kw):
        r = _orig_set_envs(*a, **kw)
        if want_loading:
            print(f"CUDA_MODULE_LOADING: sglang set {os.environ.get('CUDA_MODULE_LOADING')!r}; restoring {want_loading!r}", flush=True)
            os.environ["CUDA_MODULE_LOADING"] = want_loading
        return r

    sgl_engine._set_envs_and_config = _set_envs_keep_lazy
    # SGLang 内部の nvidia-smi 呼び出しが絶対パスの nvidia-smi に解決されることを起動前に確認する
    from sglang.srt.utils.common import get_nvgpu_memory_capacity
    print(f"nvidia-smi resolved from PATH: {shutil.which('nvidia-smi')} (expected {C.NVIDIA_SMI})", flush=True)
    assert shutil.which("nvidia-smi") == C.NVIDIA_SMI, (shutil.which("nvidia-smi"), C.NVIDIA_SMI)
    print(f"sglang get_nvgpu_memory_capacity() = {get_nvgpu_memory_capacity()} MiB", flush=True)
    t_load = time.perf_counter()
    engine = sglang.Engine(**engine_kwargs)
    print(f"engine ready in {time.perf_counter() - t_load:.1f}s", flush=True)
    sa = engine.server_args
    resolved = {k: getattr(sa, k, None) for k in (
        "mem_fraction_static", "chunked_prefill_size", "attention_backend", "disable_cuda_graph",
        "cuda_graph_max_bs", "disable_radix_cache", "max_running_requests", "context_length", "stream_interval")}
    print(f"resolved server args: {json.dumps(resolved, default=str)}", flush=True)

    # EOS 集合は bench_hf.py と同じく「モデルの eos_token_id ∪ tokenizer.eos_token_id」。このスナップショットには
    # generation_config.json が無い（HF 側は config.json から生成設定を作る）ため config.json（本体と text_config）から取る。
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    eos_ids = set()
    for c in (cfg, cfg.get("text_config") or {}):
        ge = c.get("eos_token_id")
        eos_ids |= set([ge] if isinstance(ge, int) else (ge or []))
    eos_ids = sorted(eos_ids | ({tok.eos_token_id} if tok.eos_token_id is not None else set()))
    hf_doc = json.loads((C.BASELINE_DIR / "hf" / "results.json").read_text(encoding="utf-8"))
    assert eos_ids == hf_doc["config"]["eos_token_ids"], (eos_ids, hf_doc["config"]["eos_token_ids"])
    print(f"eos_token_ids (stop disabled via ignore_eos, still selectable; same as hf/results.json): {eos_ids}", flush=True)

    sp = {"temperature": 0.0, "max_new_tokens": C.MAX_NEW_TOKENS, "ignore_eos": True}
    print(f"sampling params: {json.dumps(sp)}", flush=True)

    def one_run(ids: list[int]):
        t0 = time.perf_counter()
        t_first, last = None, None
        for chunk in engine.generate(input_ids=ids, sampling_params=sp, stream=True):
            if t_first is None and chunk["meta_info"].get("completion_tokens", 0) >= 1:
                t_first = time.perf_counter()
            last = chunk
        t1 = time.perf_counter()
        gen = list(last["output_ids"])  # 既定（incremental_streaming_output=False）では累積の出力 ID
        return (t_first - t0) * 1000.0, (t1 - t0) * 1000.0, gen, last["meta_info"].get("finish_reason")

    hf_res = hf_doc["results"]
    peak_file = results_path.parent / f".peak_rpc.{os.getpid()}.json"
    results = {}
    for n in C.CONTEXT_LENGTHS:
        text, ids = C.build_prompt(tok, n)
        assert len(ids) == n, (n, len(ids))
        for w in range(C.WARMUP):
            ttft, total, gen, fr = one_run(ids)
            print(f"[{n}] warmup {w}: ttft_ms={ttft:.2f} total_ms={total:.2f} gen={len(gen)} finish={fr}", flush=True)
        # ピーク VRAM は計測ループだけを対象にする: ウォームアップ完了後・計測開始直前に、スケジューラ（GPU）プロセスで同期してからリセットする。
        engine.collective_rpc("bench_reset_peak", path=str(peak_file))
        reset_info = json.loads(peak_file.read_text(encoding="utf-8"))
        print(f"[{n}] reset_peak_memory_stats on scheduler: {json.dumps(reset_info)}", flush=True)
        trials, outputs = [], []
        with C.ComputeAppsPoller(interval_s=1.0, log_path=smi_log, label=f"[{n}] during trials") as poller:
            for i in range(C.TRIALS):
                ttft, total, gen, fr = one_run(ids)
                if len(gen) != C.MAX_NEW_TOKENS:
                    raise RuntimeError(f"generated {len(gen)} tokens, expected {C.MAX_NEW_TOKENS} (finish={fr})")
                m = C.trial_metrics(n, len(gen), ttft, total)
                trials.append(m)
                outputs.append(gen)
                print(f"[{n}] trial {i}: ttft_ms={ttft:.2f} total_ms={total:.2f} "
                      f"prefill_tok_s={m['prefill_tok_s']:.1f} decode_tok_s={m['decode_tok_s']:.2f}", flush=True)
        engine.collective_rpc("bench_write_peak", path=str(peak_file))
        peak = json.loads(peak_file.read_text(encoding="utf-8"))
        print(f"[{n}] peak memory on scheduler: {json.dumps(peak)}", flush=True)
        assert peak["pid"] == reset_info["pid"], (reset_info, peak)
        r = C.aggregate(trials)
        out_text = tok.decode(outputs[0])
        r.update({
            "prompt_tokens": n,
            "generated_tokens": C.MAX_NEW_TOKENS,
            "trials": trials,
            "vram_peak_scope": "measured trials only (on the SGLang scheduler/GPU process: synchronize + reset_peak_memory_stats "
                               "after warmup, max_memory_allocated/reserved after trials; includes SGLang's preallocated KV/state pools)",
            "vram_peak_allocated_mib": peak["max_memory_allocated_mib"],
            "vram_peak_reserved_mib": peak["max_memory_reserved_mib"],
            "vram_peak_scheduler_pid": peak["pid"],
            "eos_tokens_in_output_trial0": sum(t in eos_ids for t in outputs[0]),
            "outputs_identical_across_trials": all(o == outputs[0] for o in outputs),
            "output_text_trial0": out_text,
            "output_text_trial0_equals_hf": out_text == hf_res[str(n)]["output_text_trial0"],
            "prompt_head": text[:120],
            "nvidia_smi_compute_apps_during": poller.records,
            "nvidia_smi_compute_apps_during_summary": C.summarize_compute_apps(poller.records, own_pid=os.getpid()),
        })
        sm = r["nvidia_smi_compute_apps_during_summary"]
        print(f"[{n}] compute apps during trials: polls={sm['polls']} unavailable={sm['polls_unavailable']} "
              f"own_pid={sm['own_pid']} listing_own_pid={sm['polls_listing_own_pid']} "
              f"with_other_apps={sm['polls_with_other_compute_apps']} other={json.dumps(sm['other_compute_apps'])}", flush=True)
        print(f"[{n}] median ttft_ms={r['ttft_ms']['median']:.2f} (iqr {r['ttft_ms']['iqr']:.2f}) "
              f"prefill_tok_s={r['prefill_tok_s']['median']:.1f} decode_tok_s={r['decode_tok_s']['median']:.2f} "
              f"(iqr {r['decode_tok_s']['iqr']:.2f}) vram_peak_allocated_mib={r['vram_peak_allocated_mib']:.1f} "
              f"vram_peak_reserved_mib={r['vram_peak_reserved_mib']:.1f} "
              f"identical={r['outputs_identical_across_trials']} equals_hf={r['output_text_trial0_equals_hf']}", flush=True)
        results[str(n)] = r

    doc = {
        "engine": ENGINE,
        "status": "ok",
        "model": C.MODEL_ID,
        "model_revision": C.MODEL_REVISION,
        "model_loaded_snapshot": str(snap),
        "context_lengths": C.CONTEXT_LENGTHS,
        "config": {
            "dtype": C.DTYPE, "batch_size": C.BATCH_SIZE, "do_sample": C.DO_SAMPLE, "temperature": 0.0,
            "max_new_tokens": C.MAX_NEW_TOKENS,
            "ignore_eos": "sampling_params.ignore_eos=True: EOS stop removed; EOS logits untouched (min_new_tokens not used)",
            "eos_token_ids": eos_ids, "warmup": C.WARMUP, "trials": C.TRIALS,
            "engine_args": engine_kwargs, "resolved_server_args": resolved, "sampling_params": sp,
            "timing": "Engine.generate(stream=True); TTFT = first chunk with completion_tokens>=1 received by caller",
            "prompt": "token ids from common.build_prompt (HF tokenizer of the same snapshot) passed as input_ids",
        },
        "env": {**C.env_info(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "transformers": transformers.__version__, "sglang": sglang.__version__,
                "gpu": torch.cuda.get_device_name(0)},
        "results": results,
    }
    peak_file.unlink(missing_ok=True)
    C.assert_finite(doc)
    results_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {results_path}", flush=True)
    engine.shutdown()


def write_failed(res: Path, raw: Path, rc: int) -> None:
    tail = raw.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
    reason = next((l for l in reversed(tail) if "Error" in l or "error" in l), tail[-1] if tail else "")
    doc = {"engine": ENGINE, "status": "failed", "exit_code": rc, "reason": reason.strip(),
           "raw_log": str(raw.relative_to(C.BASELINE_DIR)), "raw_log_tail": tail,
           "model": C.MODEL_ID, "model_revision": C.MODEL_REVISION, "context_lengths": C.CONTEXT_LENGTHS,
           "results": {}}
    res.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parent(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, res, smi = out_dir / "raw.log", out_dir / "results.json", out_dir / "nvidia_smi.log"
    if raw.exists() or res.exists() or smi.exists():  # 失敗試行も消さずに退避する
        (OUT_DIR / "attempts").mkdir(exist_ok=True)
        stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        for i in range(1000):
            dst = OUT_DIR / "attempts" / f"{stamp}-{i}"
            try:
                dst.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError(f"no free attempts dir for {stamp}")
        for f in (raw, res, smi):
            if f.exists():
                shutil.move(f, dst / f.name)
    env = C.sanitized_hf_env(HF_HOME)
    # ドライバ 528.24（CUDA 12.0）では CUDA 12.9 ランタイムの既定（EAGER）モジュール読み込みが
    # "named symbol not found" で全 CUDA 演算に失敗するため LAZY を明示する（vllm/attempts/20261204-165422-* 参照）。
    env.update({"CUDA_MODULE_LOADING": "LAZY", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "DO_NOT_TRACK": "1",
                # SGLang 内部の素の "nvidia-smi" 呼び出しを絶対パスの nvidia-smi に解決させる
                "PATH": os.pathsep.join([os.path.dirname(C.NVIDIA_SMI)] + [p for p in env.get("PATH", "").split(os.pathsep) if p])})
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--results", str(res), "--smi-log", str(smi)]
    with open(raw, "w", encoding="utf-8") as log:
        def w(s=""):
            log.write(s + "\n")
            log.flush()
            print(s, flush=True)
        w(f"date: {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
        w(f"invoked: {shlex.join([sys.executable] + sys.argv)} (cwd={os.getcwd()})")
        w(f"child command: {shlex.join(cmd)}")
        w(f"model: {C.MODEL_ID} revision={C.MODEL_REVISION}")
        w(f"hf env: {json.dumps(C.hf_env_report(env))}")
        w(f"CUDA_MODULE_LOADING={env['CUDA_MODULE_LOADING']} HF_HUB_OFFLINE={env['HF_HUB_OFFLINE']} PATH={env['PATH']} "
          f"BENCH_SGLANG_EXTRA_ENGINE_ARGS={env.get('BENCH_SGLANG_EXTRA_ENGINE_ARGS', '<unset>')}")
        w("=== pre-run: nvidia-smi ===")
        w(C.run_cmd([C.NVIDIA_SMI])["stdout"])
        pre = C.compute_apps()
        w(f"=== pre-run: {pre['cmd']} (rc={pre['returncode']}) ===")
        w(pre["stdout"] + pre["stderr"])
        C.append_smi_log(smi, pre, "pre-run")
        others = C.compute_apps_rows(pre)
        w(f"pre-run other compute apps on GPU: {'取得不能' if others is None else len(others)}")
        w("=== child output ===")
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             stdin=subprocess.DEVNULL)
        for line in p.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
        rc = p.wait()
        post = C.compute_apps()
        w(f"=== post-run: {post['cmd']} (rc={post['returncode']}) ===")
        w(post["stdout"] + post["stderr"])
        C.append_smi_log(smi, post, "post-run")
        post_rows = C.compute_apps_rows(post)
        w(f"post-run compute apps on GPU: {'取得不能' if post_rows is None else len(post_rows)}")
        w(f"EXIT={rc}")
    if rc != 0 or not res.exists():
        write_failed(res, raw, rc)
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--results", type=Path)
    ap.add_argument("--smi-log", type=Path)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    if a.child:
        child(a.results, a.smi_log)
    else:
        sys.exit(parent(a.out_dir.resolve()))
