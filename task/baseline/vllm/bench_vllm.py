"""vLLM ベースライン計測（Qwen/Qwen3.5-0.8B テキストのみ）。条件は bench_hf.py / common.py と同じ。

使い方（task/baseline/vllm/.venv-vllm の python で）:
    vllm/.venv-vllm/bin/python vllm/bench_vllm.py
親プロセスが事前の nvidia-smi 記録・環境記録を vllm/raw.log に書き、認証なし・オフラインの環境で子プロセス
（--child）を起動して出力を raw.log に流し込み、最後に EXIT=<終了コード> を追記する。
子が results.json を書かずに終了した場合は、親が status=failed と理由（raw.log 末尾）を results.json に書く。
計測中の nvidia-smi 生出力（compute-apps）は <出力先>/nvidia_smi.log へ逐次追記・flush する。
出力先は既定で vllm/、--out-dir で変更できる（追加の回避策で得た参考記録は vllm/reference/ に置く）。
既存の raw.log・results.json・nvidia_smi.log は消さずに vllm/attempts/<時刻>-<pid>-<連番>/ へ退避する。

VRAM ピーク: bench_hf.py と同じく、推論を実際に行う GPU ワーカープロセスで、ウォームアップ直後に
torch.cuda.synchronize() → reset_peak_memory_stats() を行い、計測区間の max_memory_allocated / max_memory_reserved を取る
（vllm/bench_vllm_worker_ext.py を worker_extension_cls として混ぜ込み、collective_rpc で呼ぶ）。

計測方法: vLLM の LLMEngine（既定のエンジン構成）にトークン ID 列を直接渡し、step() を回してストリーミング出力を受け取る。
TTFT = add_request 直前〜1 トークン目を含む出力を受け取った時刻、total = 〜128 トークン目を受け取った時刻。
greedy（temperature=0）、ignore_eos=True（EOS で止めないだけで EOS のロジットは変えない。min_tokens は使わない）、
プレフィックスキャッシュは無効（同一プロンプトを繰り返すため、有効だと 2 回目以降の prefill が省略される）。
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

ENGINE = "vllm"
OUT_DIR = HERE
HF_HOME = HERE / ".venv-vllm" / "hf-home"
MAX_MODEL_LEN = max(C.CONTEXT_LENGTHS) + C.MAX_NEW_TOKENS
GPU_MEMORY_UTILIZATION = 0.80  # 画面表示等で ~2GB 使用中の 24GB GPU。既定 0.9 では起動時の空き不足になり得るため


def child(results_path: Path, smi_log: Path) -> None:
    import torch
    import transformers
    import vllm
    from transformers import AutoTokenizer
    from vllm import EngineArgs, LLMEngine, SamplingParams

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(C.MODEL_ID, revision=C.MODEL_REVISION, local_files_only=True))
    print(f"revision requested={C.MODEL_REVISION} resolved_snapshot={snap}", flush=True)
    assert snap.name == C.MODEL_REVISION, (snap, C.MODEL_REVISION)

    engine_kwargs = dict(
        model=str(snap), tokenizer=str(snap), dtype=C.DTYPE, seed=0,
        max_model_len=MAX_MODEL_LEN, max_num_seqs=C.BATCH_SIZE,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False, disable_log_stats=True,
        limit_mm_per_prompt={"image": 0, "video": 0},  # テキストのみ（視覚塔のプロファイル・入力を無効化）
        # GPU ワーカー側でピーク統計をリセット・取得するための拡張（PYTHONPATH に vllm/ を入れて import させる）
        worker_extension_cls="bench_vllm_worker_ext.BenchPeakExtension",
    )
    extra = json.loads(os.environ.get("BENCH_VLLM_EXTRA_ENGINE_ARGS", "{}"))  # 回避策を試すときだけ使う（raw.log に記録）
    engine_kwargs.update(extra)
    print(f"engine args: {json.dumps(engine_kwargs)}", flush=True)
    t_load = time.perf_counter()
    engine = LLMEngine.from_engine_args(EngineArgs(**engine_kwargs))
    print(f"engine ready in {time.perf_counter() - t_load:.1f}s", flush=True)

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

    sp = SamplingParams(temperature=0.0, max_tokens=C.MAX_NEW_TOKENS, ignore_eos=True, seed=0)
    print(f"sampling params: {sp}", flush=True)
    counter = [0]

    def one_run(ids: list[int]):
        counter[0] += 1
        rid = f"r{counter[0]}"
        t0 = time.perf_counter()
        engine.add_request(rid, {"prompt_token_ids": ids}, sp)
        t_first, out = None, None
        while engine.has_unfinished_requests():
            for o in engine.step():
                if o.request_id != rid:
                    continue
                if t_first is None and len(o.outputs[0].token_ids) >= 1:
                    t_first = time.perf_counter()
                if o.finished:
                    out = o
        t1 = time.perf_counter()
        gen = list(out.outputs[0].token_ids)
        return (t_first - t0) * 1000.0, (t1 - t0) * 1000.0, gen, out.outputs[0].finish_reason

    hf_res = hf_doc["results"]
    results = {}
    for n in C.CONTEXT_LENGTHS:
        text, ids = C.build_prompt(tok, n)
        assert len(ids) == n, (n, len(ids))
        for w in range(C.WARMUP):
            ttft, total, gen, fr = one_run(ids)
            print(f"[{n}] warmup {w}: ttft_ms={ttft:.2f} total_ms={total:.2f} gen={len(gen)} finish={fr}", flush=True)
        # ピーク VRAM は計測ループだけを対象にする: ウォームアップ完了後・計測開始直前に、GPU ワーカーで同期してからリセットする。
        reset_info = engine.collective_rpc("bench_reset_peak")
        print(f"[{n}] reset_peak_memory_stats on GPU worker(s): {json.dumps(reset_info)}", flush=True)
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
        peaks = engine.collective_rpc("bench_read_peak")
        print(f"[{n}] peak memory on GPU worker(s): {json.dumps(peaks)}", flush=True)
        assert len(peaks) == 1 and peaks[0]["pid"] == reset_info[0]["pid"], (reset_info, peaks)
        r = C.aggregate(trials)
        out_text = tok.decode(outputs[0])
        r.update({
            "prompt_tokens": n,
            "generated_tokens": C.MAX_NEW_TOKENS,
            "trials": trials,
            "vram_peak_scope": "measured trials only (on the vLLM GPU worker process: synchronize + reset_peak_memory_stats "
                               "after warmup, max_memory_allocated/reserved after trials; includes vLLM's preallocated KV cache "
                               "and CUDA graph pool held in torch's caching allocator)",
            "vram_peak_allocated_mib": peaks[0]["max_memory_allocated_mib"],
            "vram_peak_reserved_mib": peaks[0]["max_memory_reserved_mib"],
            "vram_peak_worker_pid": peaks[0]["pid"],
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
            "ignore_eos": "SamplingParams(ignore_eos=True): EOS stop removed; EOS logits untouched (min_tokens not used)",
            "eos_token_ids": eos_ids, "warmup": C.WARMUP, "trials": C.TRIALS,
            "engine_args": engine_kwargs, "sampling_params": repr(sp),
            "timing": "LLMEngine.add_request -> step() loop; TTFT = first output containing >=1 token received by caller",
            "prompt": "token ids from common.build_prompt (HF tokenizer of the same snapshot) passed as prompt_token_ids",
            "child_env_workarounds": {k: os.environ.get(k) for k in ("CUDA_MODULE_LOADING", "VLLM_USE_FLASHINFER_SAMPLER")},
        },
        "env": {**C.env_info(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "transformers": transformers.__version__, "vllm": vllm.__version__,
                "gpu": torch.cuda.get_device_name(0)},
        "results": results,
    }
    C.assert_finite(doc)
    results_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {results_path}", flush=True)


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
    env.update({"CUDA_MODULE_LOADING": "LAZY", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
                # 起動時のサンプラーウォームアップが FlashInfer の JIT ビルド（ninja/nvcc 必要）で失敗するため、
                # PyTorch 実装のサンプラーを使う（計測は greedy なので fused サンプラーはもともと使われない）。
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "PYTHONPATH": os.pathsep.join([str(HERE)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])})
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
        w(f"CUDA_MODULE_LOADING={env['CUDA_MODULE_LOADING']} HF_HUB_OFFLINE={env['HF_HUB_OFFLINE']} VLLM_NO_USAGE_STATS={env['VLLM_NO_USAGE_STATS']} "
          f"VLLM_USE_FLASHINFER_SAMPLER={env['VLLM_USE_FLASHINFER_SAMPLER']} "
          f"PYTHONPATH={env['PYTHONPATH']} BENCH_VLLM_EXTRA_ENGINE_ARGS={env.get('BENCH_VLLM_EXTRA_ENGINE_ARGS', '<unset>')}")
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
