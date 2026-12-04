"""HF Transformers ベースライン計測（Qwen/Qwen3.5-0.8B テキストのみ）。

使い方（task/baseline/.venv-hf の python で）:
    .venv-hf/bin/python bench_hf.py
親プロセスが事前の nvidia-smi 記録・環境記録を hf/raw.log に書き、認証なしの環境で子プロセス
（--child）を起動して出力を raw.log に流し込み、最後に EXIT=<終了コード> を追記する。
計測中の nvidia-smi --query-compute-apps 生出力は hf/nvidia_smi.log へ逐次追記・flush する。
既存の hf/raw.log・hf/results.json・hf/nvidia_smi.log は消さずに hf/attempts/<時刻>-<pid>-<連番>/ へ退避する（既存ディレクトリは再利用しない）。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT_DIR = C.BASELINE_DIR / "hf"
HF_HOME = C.BASELINE_DIR / ".venv-hf" / "hf-home"


LINEAR_ATTN_FUNCS = ("gated_delta_rule", "causal_conv1d", "GatedDeltaNet", "RMSNormGated")


def trace_linear_attention(model, tok) -> dict:
    """計測外の短い生成（prefill + decode）を sys.setprofile で追跡し、線形アテンション系で実際に呼ばれた
    Python 関数（qualname と定義ファイル）を記録する。どの実装が選ばれたかを固定文字列ではなく実行結果から得る。"""
    import importlib.util
    import torch

    called: dict[tuple[str, str], int] = {}

    def prof(frame, event, arg):
        if event == "call":
            co = frame.f_code
            if any(k in co.co_qualname for k in LINEAR_ATTN_FUNCS):
                key = (co.co_qualname, co.co_filename)
                called[key] = called.get(key, 0) + 1

    ids = torch.tensor([tok("The capital of France is", add_special_tokens=False)["input_ids"]], device="cuda")
    sys.setprofile(prof)
    try:
        with torch.inference_mode():
            model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                           max_new_tokens=4, pad_token_id=tok.pad_token_id)
    finally:
        sys.setprofile(None)
    return {
        "method": "sys.setprofile during an untimed 4-token generate (prefill + decode paths)",
        "called_functions": [{"qualname": q, "file": f, "calls": n} for (q, f), n in sorted(called.items())],
        "installed_packages": {m: importlib.util.find_spec(m) is not None for m in ("fla", "causal_conv1d", "kernels")},
    }


def verify_eos_selectable(model, tok, eos_ids) -> dict:
    """EOS が最大スコアのとき greedy で EOS が選ばれ、その後も生成が続くことを確認する（計測外）。
    短い答えで終わるチャット入力を使い、各ステップの生ロジット（logits processor 適用前）の argmax と
    実際に選ばれたトークンが一致すること、EOS が選ばれた後にもトークンが生成されていることを assert する。"""
    import torch

    msgs = [{"role": "user", "content": "What is 2+2? Reply with just the number."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device="cuda")
    n_new = 32
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=n_new, pad_token_id=tok.pad_token_id,
                             return_dict_in_generate=True, output_logits=True, output_scores=True)
    gen = out.sequences[0, ids.shape[1]:].tolist()
    raw_argmax = [int(l[0].float().argmax()) for l in out.logits]
    score_argmax = [int(s[0].float().argmax()) for s in out.scores]
    eos_steps = [i for i, t in enumerate(gen) if t in eos_ids]
    eos_was_raw_max = [i for i in eos_steps if raw_argmax[i] == gen[i]]
    res = {
        "prompt": text, "max_new_tokens": n_new, "generated_tokens": len(gen),
        "generated_ids": gen, "generated_text": tok.decode(gen),
        "greedy_matches_raw_logit_argmax_all_steps": raw_argmax == gen,
        "greedy_matches_processed_score_argmax_all_steps": score_argmax == gen,
        "eos_steps": eos_steps, "eos_steps_where_eos_was_raw_logit_max": eos_was_raw_max,
        "tokens_after_first_eos": (len(gen) - eos_steps[0] - 1) if eos_steps else 0,
    }
    assert len(gen) == n_new, res
    assert res["greedy_matches_raw_logit_argmax_all_steps"], res
    assert eos_was_raw_max and res["tokens_after_first_eos"] > 0, res
    return res


def child(results_path: Path, smi_log: Path) -> None:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION)
    # テキストのみ: AutoModelForCausalLM は Qwen3_5ForCausalLM（視覚塔を読まない）になる。
    # Hub kernels は無効化（Hub からリモートカーネルを取得・実行しない）。実際に選ばれた実装は trace で記録する。
    model = AutoModelForCausalLM.from_pretrained(
        C.MODEL_ID, revision=C.MODEL_REVISION, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    ).eval()
    # transformers 5 は config._commit_hash を持たないため、同じ revision で解決されるスナップショットのパスで確認する。
    from transformers.utils import cached_file
    snap = Path(cached_file(C.MODEL_ID, "config.json", revision=C.MODEL_REVISION)).parent
    commit = snap.name
    print(f"revision requested={C.MODEL_REVISION} resolved_snapshot={snap}", flush=True)
    assert commit == C.MODEL_REVISION, (snap, C.MODEL_REVISION)
    linear_attn = trace_linear_attention(model, tok)
    print(f"linear attention trace: {json.dumps(linear_attn, ensure_ascii=False)}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model={type(model).__name__} params={n_params} attn={model.config._attn_implementation}", flush=True)
    assert model.dtype == torch.bfloat16

    # EOS 無視: EOS のスコアは変えず（min_new_tokens は EOS のロジットを -inf にして greedy の選択を変えるので使わない）、
    # EOS による停止だけを外す。transformers 5 の generate は model.generation_config の eos_token_id から
    # EosTokenCriteria を作るため、そこを None にすると停止条件だけが消え、ロジット処理は変わらない。
    eos_ids = model.generation_config.eos_token_id
    eos_ids = sorted({eos_ids} if isinstance(eos_ids, int) else set(eos_ids or []))
    eos_ids = sorted(set(eos_ids) | ({tok.eos_token_id} if tok.eos_token_id is not None else set()))
    model.generation_config.eos_token_id = None
    print(f"eos_token_ids (stop disabled, still selectable): {eos_ids}", flush=True)
    eos_check = verify_eos_selectable(model, tok, eos_ids)
    print(f"eos selectable check: {json.dumps(eos_check, ensure_ascii=False)}", flush=True)

    class FirstTokenTimer:
        """generate の streamer: 1 回目の put はプロンプト、2 回目が 1 トークン目。"""

        def __init__(self):
            self.calls = 0
            self.t_first = None

        def put(self, value):
            self.calls += 1
            if self.calls == 2:
                torch.cuda.synchronize()
                self.t_first = time.perf_counter()

        def end(self):
            pass

    gen_kwargs = dict(
        do_sample=C.DO_SAMPLE,
        max_new_tokens=C.MAX_NEW_TOKENS,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )

    def one_run(input_ids):
        timer = FirstTokenTimer()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                 streamer=timer, **gen_kwargs)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gen = out[0, input_ids.shape[1]:].tolist()
        return (timer.t_first - t0) * 1000.0, (t1 - t0) * 1000.0, gen

    results = {}
    for n in C.CONTEXT_LENGTHS:
        text, ids = C.build_prompt(tok, n)
        assert len(ids) == n, (n, len(ids))
        input_ids = torch.tensor([ids], device="cuda")
        torch.cuda.empty_cache()
        for w in range(C.WARMUP):
            ttft, total, gen = one_run(input_ids)
            print(f"[{n}] warmup {w}: ttft_ms={ttft:.2f} total_ms={total:.2f} gen={len(gen)}", flush=True)
        # ピーク VRAM は計測ループだけを対象にする: ウォームアップ完了後・計測開始直前に同期してからリセットする。
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        trials, outputs = [], []
        with C.ComputeAppsPoller(interval_s=1.0, log_path=smi_log, label=f"[{n}] during trials") as poller:
            for i in range(C.TRIALS):
                ttft, total, gen = one_run(input_ids)
                if len(gen) != C.MAX_NEW_TOKENS:
                    raise RuntimeError(f"generated {len(gen)} tokens, expected {C.MAX_NEW_TOKENS}")
                m = C.trial_metrics(n, len(gen), ttft, total)
                trials.append(m)
                outputs.append(gen)
                print(f"[{n}] trial {i}: ttft_ms={ttft:.2f} total_ms={total:.2f} "
                      f"prefill_tok_s={m['prefill_tok_s']:.1f} decode_tok_s={m['decode_tok_s']:.2f}", flush=True)
        r = C.aggregate(trials)
        r.update({
            "prompt_tokens": n,
            "generated_tokens": C.MAX_NEW_TOKENS,
            "trials": trials,
            "vram_peak_scope": "measured trials only (reset_peak_memory_stats after warmup + synchronize)",
            "vram_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "vram_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "eos_tokens_in_output_trial0": sum(t in eos_ids for t in outputs[0]),
            "outputs_identical_across_trials": all(o == outputs[0] for o in outputs),
            "output_text_trial0": tok.decode(outputs[0]),
            "prompt_head": text[:120],
            "nvidia_smi_compute_apps_during": poller.records,
            "nvidia_smi_compute_apps_during_summary": C.summarize_compute_apps(poller.records, own_pid=os.getpid()),
        })
        sm = r["nvidia_smi_compute_apps_during_summary"]
        print(f"[{n}] compute apps during trials: polls={sm['polls']} unavailable={sm['polls_unavailable']} "
              f"own_pid={sm['own_pid']} listing_own_pid={sm['polls_listing_own_pid']} "
              f"with_other_apps={sm['polls_with_other_compute_apps']} other={json.dumps(sm['other_compute_apps'])}", flush=True)
        print(f"[{n}] median ttft_ms={r['ttft_ms']['median']:.2f} prefill_tok_s={r['prefill_tok_s']['median']:.1f} "
              f"decode_tok_s={r['decode_tok_s']['median']:.2f} vram_peak_allocated_mib={r['vram_peak_allocated_mib']:.1f}",
              flush=True)
        results[str(n)] = r

    doc = {
        "engine": "hf_transformers",
        "model": C.MODEL_ID,
        "model_revision": C.MODEL_REVISION,
        "model_loaded_commit": commit,
        "model_class": type(model).__name__,
        "model_params": n_params,
        "context_lengths": C.CONTEXT_LENGTHS,
        "config": {
            "dtype": C.DTYPE, "batch_size": C.BATCH_SIZE, "do_sample": C.DO_SAMPLE,
            "max_new_tokens": C.MAX_NEW_TOKENS, "ignore_eos": "generation_config.eos_token_id=None (EOS stop criterion removed; EOS logits untouched)",
            "eos_token_ids": eos_ids, "eos_selectable_check": eos_check,
            "warmup": C.WARMUP, "trials": C.TRIALS, "attn_implementation": model.config._attn_implementation,
            "use_kernels": False, "USE_HUB_KERNELS": os.environ.get("USE_HUB_KERNELS"),
            "linear_attention_trace": linear_attn,
        },
        "env": {**C.env_info(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
        "results": results,
    }
    C.assert_finite(doc)
    results_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {results_path}", flush=True)


def parent() -> int:
    OUT_DIR.mkdir(exist_ok=True)
    raw, res, smi = OUT_DIR / "raw.log", OUT_DIR / "results.json", OUT_DIR / "nvidia_smi.log"
    if raw.exists() or res.exists() or smi.exists():  # 失敗試行も消さずに退避する（試行ごとに新しいディレクトリを確保）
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
    env.update({"USE_HUB_KERNELS": "NO", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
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
        w(f"USE_HUB_KERNELS={env['USE_HUB_KERNELS']} HF_HUB_OFFLINE={env['HF_HUB_OFFLINE']}")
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
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--results", type=Path)
    ap.add_argument("--smi-log", type=Path)
    a = ap.parse_args()
    if a.child:
        child(a.results, a.smi_log)
    else:
        sys.exit(parent())
