"""T5fix-A：シード decode とベースライン decode の 1 ステップ内訳を測るプロファイラ。
（単体ベンチは 50 回ずつ積んで同期し、起動キュー満杯による CPU 側の待ちを避ける）

実行例：
  $PY task/qwen/bigmoves/logs/T5fix/profile_step.py --seed task/qwen_bigmoves/initial.py \
      --baseline task/qwen/initial.py --out out.json [--quick]

測るもの（すべて同じプロセス・同じモデル）：
  1. E2E：evaluate.py と同じ形（ホールドアウト全件 × max_new_tokens、return_logits=False、前後で synchronize）で
     シードとベースラインを交互に N 回ずつ（既定 5、--quick は 2）。最初に各 1 回のウォームアップ（evaluate.py と同様）。
  2. per_step_ms（単体ベンチ）：model.model 1 ステップ、シードの head 経路、参照 head（F.linear+argmax）、ループ内の上乗せ。
     それぞれ cpu_enqueue（ループで積み終えるまでの CPU 時間）と wall（最後に synchronize するまで）を ms/step で。
  3. insitu：実際の decode_greedy の中で、model.model の forward フック（前後）と、シード側の関数ラッパ
     （--wrap-fn、既定 _screen_graph,_screen_argmax,_get_head）で CPU 時刻を記録し、1 ステップを
     model.model / ステップ間の隙間（head + 帳簿）/ decode の前後に分ける。シードの内部名が変わっても
     model.model のフックだけで「model.model 以外」の時間は取れる（タスク B の変種にもそのまま使える）。
  4. per_decode_ms：_get_head（_artifacts_dir 解決を含む）、maxcnt.zero_、maxcnt.item() の単体コストと、insitu の前後。
  5. host_syncs_per_step：set_sync_debug_mode('warn') の下でのシード 1 decode の同期警告数 / ステップ数。
     警告が本当に拾えることを、既知の .item() 1 回で較正する（calibration_item_warnings）。
  6. gc：decode 中の Python GC の回数と停止時間（gc.callbacks）。
  7. aten_ops_per_step：torch.profiler（CPU のみ）で 1 decode の aten 演算数 / ステップ。

測れなかった項目は null にし、理由を *_note に書く。数値は作らない。
"""
import argparse
import datetime
import gc
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]


def load_module(path, name):
    """evaluate.py の _load_decode と同じく、ファイルのソースをそのまま実行してモジュールを作る。"""
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def env_info():
    info = {"measured_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if os.path.exists("/usr/lib/wsl/lib/nvidia-smi") else None)
    info["nvidia_smi"] = smi
    if smi:
        try:
            apps = subprocess.run([smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
            info["gpu_processes"] = [a for a in apps if a.strip() and not a.startswith(f"{os.getpid()},")]
            info["gpu_processes_note"] = ("WSL2 では nvidia-smi が他プロセスを列挙しないことがある。空でも他プロセスがいないとは限らない"
                                          "（gpu 欄の memory.used は本スクリプトが CUDA を初期化する前の値）")
            gpu = subprocess.run([smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            info["gpu"] = gpu
        except Exception as exc:  # noqa: BLE001
            info["gpu_processes"] = None
            info["gpu_processes_note"] = f"nvidia-smi failed: {exc}"
    else:
        info["gpu_processes"] = None
        info["gpu_processes_note"] = "nvidia-smi not found"
    try:
        info["loadavg"] = list(os.getloadavg())
        ps = subprocess.run(["ps", "-eo", "pid,pcpu,comm", "--sort=-pcpu"], capture_output=True, text=True, timeout=30).stdout
        info["top_cpu_processes"] = [l.strip() for l in ps.splitlines()[1:6]]
    except Exception as exc:  # noqa: BLE001
        info["top_cpu_note"] = str(exc)
    info["cpu_count"] = os.cpu_count()
    return info


class GcTimer:
    def __init__(self):
        self.t0 = None
        self.count = 0
        self.total = 0.0
        gc.callbacks.append(self)

    def __call__(self, phase, info):
        if phase == "start":
            self.t0 = time.perf_counter()
        elif self.t0 is not None:
            self.total += time.perf_counter() - self.t0
            self.count += 1
            self.t0 = None

    def snap(self):
        return self.count, self.total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default=str(REPO / "task/qwen_bigmoves/prompts_holdout.json"))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--runs", type=int, default=None, help="E2E の交互計測回数（既定 5、--quick は 2）")
    ap.add_argument("--wrap-fn", default="_screen_graph,_screen_argmax,_get_head",
                    help="insitu で時間を記録するシードのモジュール関数（存在するものだけ）")
    ap.add_argument("--head-fn", default="_screen_graph",
                    help="head_seed 単体ベンチで呼ぶ関数。署名 (d, weight, h)、d は _get_head(weight)")
    args = ap.parse_args()
    n_runs = args.runs or (2 if args.quick else 5)
    n_head = 200 if args.quick else 1000
    n_insitu = 1 if args.quick else 3

    t_start = time.perf_counter()
    result = {"args": {"seed": args.seed, "baseline": args.baseline, "prompts": args.prompts, "quick": args.quick,
                       "runs": n_runs, "LM_HEAD_ARTIFACTS_DIR": os.environ.get("LM_HEAD_ARTIFACTS_DIR")}}
    result["env"] = env_info()

    base = load_module(args.baseline, "qwen_baseline")
    torch = base.torch
    F = torch.nn.functional
    # evaluate.py と同じ：initial.py の load_model_and_tokenizer（同じ MODEL_ID / MODEL_REVISION）。
    model, tokenizer = base.load_model_and_tokenizer()
    seed = load_module(args.seed, "qwen_candidate")
    result["model_revision"] = base.MODEL_REVISION
    assert getattr(seed, "MODEL_REVISION", base.MODEL_REVISION) == base.MODEL_REVISION

    holdout = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    max_new = holdout["max_new_tokens"]
    inputs = [tokenizer(p["text"], return_tensors="pt").input_ids.to("cuda") for p in holdout["prompts"]]
    token_count = max_new * len(inputs)
    W = model.lm_head.weight
    progs = {"seed": seed.decode_greedy, "baseline": base.decode_greedy}
    gct = GcTimer()

    def run_all(fn):
        xs = [x.clone() for x in inputs]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = [fn(model, x, max_new, eos_token_id=None, return_logits=False) for x in xs]
        torch.cuda.synchronize()
        return token_count / (time.perf_counter() - t0), outs

    # ---- 1. E2E（交互）----
    with torch.inference_mode():
        _, ref_outs = run_all(progs["baseline"])  # ウォームアップ
        _, s_outs = run_all(progs["seed"])        # ウォームアップ（head の構築とグラフ捕捉を含む）
        tokens_equal = all(torch.equal(a, b) for a, b in zip(ref_outs, s_outs))
        rates = {"seed": [], "baseline": []}
        gc_e2e = {"seed": [0, 0.0], "baseline": [0, 0.0]}
        for i in range(n_runs):
            order = ("seed", "baseline") if i % 2 == 0 else ("baseline", "seed")
            for name in order:
                c0, g0 = gct.snap()
                rate, outs = run_all(progs[name])
                c1, g1 = gct.snap()
                gc_e2e[name][0] += c1 - c0
                gc_e2e[name][1] += g1 - g0
                rates[name].append(rate)
                tokens_equal &= all(torch.equal(a, b) for a, b in zip(ref_outs, outs))
            print(f"run {i}: seed {rates['seed'][-1]:.3f} baseline {rates['baseline'][-1]:.3f}", flush=True)
    result["seed_tok_s"] = r(med(rates["seed"]))
    result["baseline_tok_s"] = r(med(rates["baseline"]))
    result["ratio"] = r(result["seed_tok_s"] / result["baseline_tok_s"], 5)
    result["seed_tok_s_runs"] = [r(x) for x in rates["seed"]]
    result["baseline_tok_s_runs"] = [r(x) for x in rates["baseline"]]
    result["ratio_pairwise_median"] = r(med([s / b for s, b in zip(rates["seed"], rates["baseline"])]), 5)
    result["tokens_equal"] = bool(tokens_equal)
    result["ms_per_token"] = {"seed": r(1e3 / result["seed_tok_s"]), "baseline": r(1e3 / result["baseline_tok_s"]),
                              "diff_seed_minus_baseline": r(1e3 / result["seed_tok_s"] - 1e3 / result["baseline_tok_s"])}
    result["gc_during_e2e"] = {k: {"collections_per_run": r(v[0] / n_runs, 2), "ms_per_token": r(1e3 * v[1] / (n_runs * token_count))}
                               for k, v in gc_e2e.items()}
    print("E2E", result["seed_tok_s"], result["baseline_tok_s"], result["ratio"], "tokens_equal", tokens_equal, flush=True)

    # ---- 3. insitu（実 decode の中の CPU 時刻）----
    rec = {"pre": [], "post": [], "lm_pre": [], "lm_post": [], "fn": {}}
    hooks = [
        model.model.register_forward_pre_hook(lambda m, a: rec["pre"].append(time.perf_counter())),
        model.model.register_forward_hook(lambda m, a, o: rec["post"].append(time.perf_counter())),
        model.lm_head.register_forward_pre_hook(lambda m, a: rec["lm_pre"].append(time.perf_counter())),
        model.lm_head.register_forward_hook(lambda m, a, o: rec["lm_post"].append(time.perf_counter())),
    ]
    wrapped = {}
    for fname in [f for f in args.wrap_fn.split(",") if f]:
        orig = getattr(seed, fname, None)
        if not callable(orig):
            continue

        def make(orig, fname):
            def w(*a, **k):
                t0 = time.perf_counter()
                try:
                    return orig(*a, **k)
                finally:
                    rec["fn"].setdefault(fname, []).append(time.perf_counter() - t0)
            return w
        wrapped[fname] = orig
        setattr(seed, fname, make(orig, fname))

    def insitu(name):
        per = {k: [] for k in ("step_total", "model_model", "gap", "gap_minus_wrapped", "lm_head", "gap_minus_lm_head",
                               "prologue", "epilogue", "tail_sync", "decode_wall")}
        fn_tot = {}
        with torch.inference_mode():
            for _ in range(n_insitu):
                for x in inputs:
                    xs = x.clone()
                    for k in ("pre", "post", "lm_pre", "lm_post"):
                        rec[k].clear()
                    rec["fn"].clear()
                    torch.cuda.synchronize()
                    t_in = time.perf_counter()
                    progs[name](model, xs, max_new, eos_token_id=None, return_logits=False)
                    t_out = time.perf_counter()
                    torch.cuda.synchronize()
                    t_sync = time.perf_counter()
                    pre, post = rec["pre"], rec["post"]
                    n = len(pre)
                    if n != max_new or len(post) != n:
                        raise RuntimeError(f"{name}: model.model が {n} 回呼ばれた（{max_new} を想定）")
                    mm = [post[i] - pre[i] for i in range(n)]
                    gaps = [pre[i + 1] - post[i] for i in range(n - 1)]
                    per["model_model"].append(sum(mm) / n)
                    per["gap"].append(sum(gaps) / (n - 1))
                    per["step_total"].append((post[-1] - pre[0]) / (n - 1))
                    per["prologue"].append(pre[0] - t_in)
                    per["epilogue"].append(t_out - post[-1])
                    per["tail_sync"].append(t_sync - t_out)
                    per["decode_wall"].append(t_sync - t_in)
                    # ステップ間に呼ばれたラップ関数の時間（最初の pre より前・最後の post より後は除く）
                    wsum = 0.0
                    for fname, ts in rec["fn"].items():
                        fn_tot.setdefault(fname, []).append(sum(ts) / n)
                        fn_tot.setdefault(fname + "_calls_per_decode", []).append(len(ts))
                    if name == "seed" and wrapped:
                        # 最上位のラップ関数（_screen_graph など）のステップ内時間。_get_head はステップの外。
                        inner = [f for f in rec["fn"] if f != "_get_head"]
                        # 入れ子（_screen_graph → _screen_argmax）でも外側が最大なので、合計時間が最大の関数を head とみなす
                        top = max(inner, key=lambda f: sum(rec["fn"][f])) if inner else None
                        if top:
                            wsum = sum(rec["fn"][top][:n - 1]) / (n - 1)
                            per["gap_minus_wrapped"].append(per["gap"][-1] - wsum)
                    if len(rec["lm_pre"]) == n:
                        lm = [rec["lm_post"][i] - rec["lm_pre"][i] for i in range(n)]
                        per["lm_head"].append(sum(lm) / n)
                        per["gap_minus_lm_head"].append(per["gap"][-1] - sum(lm[:n - 1]) / (n - 1))
        out = {k: r(1e3 * med(v)) if v else None for k, v in per.items()}
        out["fn_ms_per_step"] = {k: (r(med(v), 1) if k.endswith("_calls_per_decode") else r(1e3 * med(v)))
                                 for k, v in fn_tot.items()}
        return out

    def insitu_safe(name):
        try:
            return insitu(name)
        except RuntimeError as exc:  # model.model を 64 回呼ばない変種など。数値は作らず null と理由を残す
            out = {k: None for k in ("step_total", "model_model", "gap", "gap_minus_wrapped", "lm_head", "gap_minus_lm_head",
                                     "prologue", "epilogue", "tail_sync", "decode_wall")}
            out["fn_ms_per_step"] = {}
            out["error"] = str(exc)
            return out

    ins = {"seed": insitu_safe("seed"), "baseline": insitu_safe("baseline")}
    for h in hooks:
        h.remove()
    for fname, orig in wrapped.items():
        setattr(seed, fname, orig)
    ins["note"] = ("ms。model_model/gap/step_total/lm_head は ms/step、prologue/epilogue/tail_sync/decode_wall は ms/decode。"
                   "gap = model.model の後フックから次ステップの前フックまで（シード：head + 帳簿、ベースライン：CausalLM の外側 + lm_head + argmax + 帳簿）。"
                   "フックとラッパの分だけ実測より数 µs/step 重い。CPU 律速なので CPU 時刻の差がほぼそのまま wall の差になる。")
    result["insitu_ms"] = ins
    print("insitu", json.dumps(ins), flush=True)

    # ---- 2. per_step_ms（単体ベンチ）----
    def bench(fn, n, warm=10, batch=50):
        # batch 回ずつ積んで synchronize する。連続で何百回も積むと CUDA の起動キューが埋まり、
        # CPU 側が GPU 待ちで止まって cpu_enqueue が wall に引きずられるため（T5fix 初回の全設定で確認）。
        for _ in range(warm):
            fn()
        torch.cuda.synchronize()
        cpu, wall = [], []
        for _ in range(max(1, n // batch)):
            c0 = time.perf_counter()
            for _ in range(batch):
                fn()
            c1 = time.perf_counter()
            torch.cuda.synchronize()
            c2 = time.perf_counter()
            cpu.append((c1 - c0) / batch)
            wall.append((c2 - c0) / batch)
        return {"cpu_enqueue": 1e3 * statistics.median(cpu), "wall": 1e3 * statistics.median(wall)}

    def agg(list_of):
        return {k: r(med([d[k] for d in list_of])) for k in ("cpu_enqueue", "wall")}

    per_step = {}
    with torch.inference_mode():
        # model.model：各プロンプトを prefill し、実 decode と同じ 64 ステップ分を積む（キャッシュも同じだけ伸びる）。
        mm_runs = []
        for _ in range(n_insitu):
            for x in inputs:
                o = model.model(input_ids=x, use_cache=True)
                pkv = o.past_key_values
                cur = x[:, -1:]
                for _ in range(3):  # ウォームアップ
                    o = model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
                torch.cuda.synchronize()
                c0 = time.perf_counter()
                for _ in range(max_new):
                    o = model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
                c1 = time.perf_counter()
                torch.cuda.synchronize()
                c2 = time.perf_counter()
                mm_runs.append({"cpu_enqueue": 1e3 * (c1 - c0) / max_new, "wall": 1e3 * (c2 - c0) / max_new})
                del pkv, o
        per_step["model_model"] = agg(mm_runs)
        per_step["model_model"]["method"] = "prefill 後に model.model を 64 回積む（キャッシュ成長込み）。各プロンプト×反復の中央値"
        per_step["model_model"]["insitu_cpu_seed"] = ins["seed"]["model_model"]
        per_step["model_model"]["insitu_cpu_baseline"] = ins["baseline"]["model_model"]

        o = model.model(input_ids=inputs[0], use_cache=True)
        h = o.last_hidden_state[:, -1, :].contiguous()
        last_hidden = o.last_hidden_state
        del o

        head_fn = getattr(seed, args.head_fn, None)
        get_head = getattr(seed, "_get_head", None)
        if callable(head_fn) and callable(get_head):
            d = get_head(W)
            hs = agg([bench(lambda: head_fn(d, W, h), n_head) for _ in range(3)])
            ids_seed = head_fn(d, W, h).clone()
            hs["matches_ref"] = bool(torch.equal(ids_seed.view(-1), F.linear(h, W).argmax(-1).view(-1)))
            hs["method"] = f"seed.{args.head_fn}(d, W, h) を {n_head} 回（h は holdout[0] の prefill 最終位置）"
        else:
            hs = {"cpu_enqueue": None, "wall": None,
                  "note": f"seed に {args.head_fn} か _get_head がない。--head-fn で指定するか insitu_cpu を使う"}
        hs["insitu_cpu"] = ins["seed"]["fn_ms_per_step"].get(args.head_fn)
        hs["insitu_gap_cpu"] = ins["seed"]["gap"]
        per_step["head_seed"] = hs

        hr = agg([bench(lambda: F.linear(h, W).argmax(-1), n_head) for _ in range(3)])
        hr["method"] = "F.linear(h, W).argmax(-1)"
        # ベースラインが実際に通る経路：CausalLM の lm_head モジュール（logits_to_keep=1 で 1 位置）+ logits[:, -1, :] + argmax
        hr["lm_head_module_path"] = agg([bench(lambda: model.lm_head(last_hidden[:, -1:, :])[:, -1, :].argmax(dim=-1), n_head)
                                         for _ in range(3)])
        hr["insitu_lm_head_cpu"] = ins["baseline"]["lm_head"]
        hr["insitu_gap_cpu_baseline"] = ins["baseline"]["gap"]
        per_step["head_ref"] = hr

        # ループの帳簿：generated_ids への書き込み、current_ids の作成、h のスライス（シード）/ logits のスライス（ベースライン）
        gen = inputs[0].new_empty((1, max_new))
        nid = torch.zeros(1, dtype=torch.int64, device="cuda")
        st = {"i": 0}

        def book_seed():
            hh = last_hidden[:, -1, :]
            gen[:, st["i"] % max_new] = nid
            st["i"] += 1
            return nid[:, None], hh

        lb = agg([bench(book_seed, n_head) for _ in range(3)])
        lb["method"] = "last_hidden_state[:, -1, :] + generated_ids[:, step] = next_ids + next_ids[:, None]"
        lb["insitu_seed_gap_minus_head"] = ins["seed"]["gap_minus_wrapped"]
        lb["insitu_baseline_gap_minus_lm_head"] = ins["baseline"]["gap_minus_lm_head"]
        lb["insitu_note"] = ("insitu_seed_gap_minus_head = シードの隙間 − ラップした head 関数。"
                             "insitu_baseline_gap_minus_lm_head = ベースラインの隙間 − lm_head（CausalLM の外側処理と argmax を含む）")
        per_step["loop_bookkeeping"] = lb
    result["per_step_ms"] = per_step
    print("per_step", json.dumps(per_step), flush=True)

    # ---- 4. per_decode_ms ----
    pdm = {}
    with torch.inference_mode():
        if callable(get_head):
            pdm["get_head"] = agg([bench(lambda: get_head(W), 2000, warm=50)])
            t0 = time.perf_counter()
            for _ in range(2000):
                seed._artifacts_dir()
            pdm["artifacts_dir_only"] = r(1e3 * (time.perf_counter() - t0) / 2000) if hasattr(seed, "_artifacts_dir") else None
            d = get_head(W)
            if "maxcnt" in d:
                pdm["maxcnt_zero"] = agg([bench(lambda: d["maxcnt"].zero_(), 2000, warm=50)])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(500):
                    int(d["maxcnt"].item())
                pdm["maxcnt_item_idle_gpu"] = r(1e3 * (time.perf_counter() - t0) / 500)
                pdm["maxcnt_item_note"] = ("GPU が空のときの .item() 往復だけ。実 decode では最後に積んだ GPU 仕事の完了待ちを含むが、"
                                           "ベースラインも計測側の synchronize で同じだけ待つので差にはならない")
            else:
                pdm["maxcnt_zero"] = pdm["maxcnt_item_idle_gpu"] = None
                pdm["maxcnt_note"] = "_get_head の戻り値に maxcnt がない"
        else:
            pdm["get_head"] = None
            pdm["get_head_note"] = "seed に _get_head がない"
    pdm["insitu_prologue_seed"] = ins["seed"]["prologue"]
    pdm["insitu_prologue_baseline"] = ins["baseline"]["prologue"]
    pdm["insitu_epilogue_seed"] = ins["seed"]["epilogue"]
    pdm["insitu_epilogue_baseline"] = ins["baseline"]["epilogue"]
    pdm["insitu_tail_sync_seed"] = ins["seed"]["tail_sync"]
    pdm["insitu_tail_sync_baseline"] = ins["baseline"]["tail_sync"]
    pdm["note"] = ("ms/decode（1 decode = 64 トークン）。insitu_prologue = decode_greedy 入口〜最初の model.model、"
                   "insitu_epilogue = 最後の model.model の戻り〜decode_greedy の戻り（最後の head・maxcnt.item() の待ちを含む）、"
                   "insitu_tail_sync = 戻った後の synchronize の待ち")
    result["per_decode_ms"] = pdm
    print("per_decode", json.dumps(pdm), flush=True)

    # ---- 5. host_syncs_per_step ----
    def count_syncs(fn):
        with torch.inference_mode():
            x = inputs[0].clone()
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("warn")
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    fn(x)
            finally:
                torch.cuda.set_sync_debug_mode(0)
            torch.cuda.synchronize()
        msgs = [str(m.message) for m in w if "ynchroniz" in str(m.message)]
        return len(msgs), [f"{m.filename}:{m.lineno}" for m in w if "ynchroniz" in str(m.message)][:10]

    with torch.inference_mode():
        probe = torch.ones(1, device="cuda")
    cal, _ = count_syncs(lambda x: probe.item())
    ns, where_s = count_syncs(lambda x: progs["seed"](model, x, max_new, eos_token_id=None, return_logits=False))
    nb, where_b = count_syncs(lambda x: progs["baseline"](model, x, max_new, eos_token_id=None, return_logits=False))
    if cal >= 1:
        result["host_syncs_per_step"] = r(ns / max_new, 5)
        result["host_syncs_detail"] = {"seed_warnings_per_decode": ns, "steps": max_new, "seed_locations": where_s,
                                       "baseline_warnings_per_decode": nb, "baseline_locations": where_b,
                                       "calibration_item_warnings": cal}
    else:
        result["host_syncs_per_step"] = None
        result["host_syncs_detail"] = {"note": "既知の .item() で警告が出ず、sync debug mode が使えなかった",
                                       "calibration_item_warnings": cal}
    print("syncs", result["host_syncs_per_step"], result["host_syncs_detail"], flush=True)

    # ---- 7. aten 演算数（CPU プロファイラ）----
    try:
        from torch.profiler import ProfilerActivity, profile
        ops = {}
        with torch.inference_mode():
            for name in ("seed", "baseline"):
                x = inputs[0].clone()
                with profile(activities=[ProfilerActivity.CPU]) as prof:
                    progs[name](model, x, max_new, eos_token_id=None, return_logits=False)
                    torch.cuda.synchronize()
                ka = {e.key: e.count for e in prof.key_averages()}
                ops[name] = ka
        aten = {k: r(sum(v for n, v in ops[k].items() if n.startswith("aten::")) / max_new, 2) for k in ops}
        names = set(ops["seed"]) | set(ops["baseline"])
        diff = sorted(((n, (ops["seed"].get(n, 0) - ops["baseline"].get(n, 0)) / max_new) for n in names),
                      key=lambda t: -abs(t[1]))
        result["aten_ops_per_step"] = {"seed": aten["seed"], "baseline": aten["baseline"],
                                       "top_diff_seed_minus_baseline": [[n, r(v, 2)] for n, v in diff[:15] if v]}
    except Exception as exc:  # noqa: BLE001
        result["aten_ops_per_step"] = None
        result["aten_ops_note"] = f"profiler failed: {exc}"

    result["elapsed_s"] = r(time.perf_counter() - t_start, 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("wrote", args.out, "elapsed", result["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
