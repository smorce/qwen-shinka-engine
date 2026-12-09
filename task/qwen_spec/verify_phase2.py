"""qwen_spec Phase 2（固定バックボーンの幅2検証）の計測と証跡検査。

  --measure         作業コピーの initial.py と prompts で公式 evaluate.py（無効→有効）、境界13セル、
                    補助検査、受理率、必要なら区間プロファイルを実行し SPEC_IMPL2.json を書く（GPU 使用）。
  --check-evidence  GPU を使わず、SPEC_IMPL2.json と作業コピーの整合を機械検査する。

evaluate.py は Path(sys.prefix).resolve().parent を TASK_DIR とするので、既存 task/qwen/.venv の Python を
起動ラッパー経由で使い、sys.prefix をこのディレクトリ直下の存在しない .venv パスに差し替える。
HF キャッシュは既存 venv の hf-home をラッパーで先に固定する（作業コピーには何も作らない）。
"""
import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
ROOT = TASK_DIR.parent.parent
EVIDENCE = TASK_DIR / "SPEC_IMPL2.json"
BASE_COMMIT = "28bfd9069588"
PROTECTED = ["task/qwen_spec/evaluate.py", "task/qwen_spec/prompts_evolve.json",
             "task/qwen_spec/prompts_holdout.json"]
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
CELLS = [(length, gen) for length in (1, 16, 512, 4096) for gen in (1, 8, 64)] + [(512, 256)]
SEED_BASE = 20261209
RANDINT_HIGH = 248044
PROFILE_REPEATS = 3

WRAPPER = r"""
import os, sys, runpy
hf_home, prefix, script = sys.argv[1:4]
del sys.argv[1:4]
for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_TOKEN_PATH",
             "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_XET_CACHE"):
    os.environ.pop(name, None)
os.environ["HF_HOME"] = hf_home
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
# initial.py が HF_HOME を書き換える前に、キャッシュ位置を Hub/Transformers の定数として確定する。
import huggingface_hub.constants, transformers.utils.hub
sys.prefix = prefix
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
"""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def find_qwen_venv():
    override = os.environ.get("QWEN_VENV")
    candidates = [Path(override)] if override else []
    candidates.append(ROOT / "task" / "qwen" / ".venv")
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            cwd=ROOT, capture_output=True, text=True)
    if common.returncode == 0:
        candidates.append(Path(common.stdout.strip()).parent / "task" / "qwen" / ".venv")
    for venv in candidates:
        if (venv / "bin" / "python").exists() and (venv / "hf-home").is_dir():
            return venv
    raise SystemExit("task/qwen/.venv with hf-home was not found; set QWEN_VENV")


def wrapped(venv, script, *args):
    return [str(venv / "bin" / "python"), "-B", "-c", WRAPPER, str(venv / "hf-home"),
            str(TASK_DIR / ".venv"), str(script), *map(str, args)]


# ---------------------------------------------------------------- 計測（子プロセス内）

def _inner(out_path, want_profile):
    import importlib.util
    import platform
    import statistics

    import torch
    import transformers

    spec = importlib.util.spec_from_file_location("qwen_candidate", TASK_DIR / "initial.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    model, tokenizer = m.load_model_and_tokenizer()
    decode = m.decode_greedy
    holdout = json.loads((TASK_DIR / "prompts_holdout.json").read_text(encoding="utf-8"))
    gen_len = holdout["max_new_tokens"]
    prompts = [(p["id"], tokenizer(p["text"], return_tensors="pt").input_ids.to("cuda"))
               for p in holdout["prompts"]]
    result = {"environment": {
        "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda, "torch": torch.__version__,
        "transformers": transformers.__version__, "python": platform.python_version(),
        "model_revision": m.MODEL_REVISION, "candidate_sha256": sha256(TASK_DIR / "initial.py"),
    }}

    def run(ids, steps, enable, eos=None, **kwargs):
        os.environ["QWEN_SPEC_ENABLE"] = "1" if enable else "0"
        m._SPEC_LAST_STATS.clear()
        out = decode(model, ids.clone(), steps, eos_token_id=eos, **kwargs)
        torch.cuda.synchronize()
        stats = {k: v for k, v in m._SPEC_LAST_STATS.items() if k != "accepted_positions"}
        return out, stats, list(m._SPEC_LAST_STATS.get("accepted_positions", []))

    def compare(ref, out):
        same_shape = tuple(ref.shape) == tuple(out.shape)
        matched = int((ref == out).sum().item()) if same_shape else 0
        return {"spec_shape": list(out.shape), "nonspec_shape": list(ref.shape), "shape_match": same_shape,
                "matched_tokens": matched, "compared_tokens": ref.numel(),
                "token_match_rate": matched / ref.numel() if ref.numel() else 1.0}

    def random_ids(length):
        generator = torch.Generator().manual_seed(SEED_BASE + length)
        return torch.randint(0, RANDINT_HIGH, (1, length), generator=generator).to("cuda")

    # 境界13セル（通常のコミット経路）。
    cells = []
    for length, steps in CELLS:
        ids = random_ids(length)
        ref, _, _ = run(ids, steps, False)
        out, stats, _ = run(ids, steps, True)
        cells.append({"input_length": length, "generation_length": steps, **compare(ref, out),
                      "spec_counters": stats})
        print(f"cell {length}x{steps}: {cells[-1]['token_match_rate']}", flush=True)
    result["boundary_suite"] = cells

    checks = {}
    # 再生回数をグラフ単位で直接数え、カウンタと突き合わせる。
    state = next(iter(model.__dict__["_qwen_backbone_static"].values()))

    class Counting:
        def __init__(self, graph):
            self.graph, self.count = graph, 0

        def replay(self):
            self.count += 1
            self.graph.replay()

    def counted(ids, steps):
        if not isinstance(state.graph, Counting):
            state.graph, state.graph2, state.restore_graph = (
                Counting(state.graph), Counting(state.graph2), Counting(state.restore_graph))
        for g in (state.graph, state.graph2, state.restore_graph):
            g.count = 0
        out, stats, positions = run(ids, steps, True)
        return out, stats, positions, {"width1": state.graph.count, "width2": state.graph2.count,
                                       "restore": state.restore_graph.count}

    # 受理率の収集（公式と同じトークン化・生成長・EOS 無効）。境界と同じ通常経路で実行する。
    acceptance = {"prompts": [], "max_new_tokens": gen_len}
    references = {}
    replay_ok = True
    for pid, ids in prompts:
        ref, _, _ = run(ids, gen_len, False)
        references[pid] = ref
        out, stats, positions, replays = counted(ids, gen_len)
        entry = {"id": pid, "input_tokens": ids.shape[1], **compare(ref, out),
                 **{k: stats[k] for k in ("proposed", "accepted", "cycles", "new_tokens")},
                 "counters": stats, "graph_replays": replays, "accepted_positions": positions}
        acceptance["prompts"].append(entry)
        # 全受理では幅1 graph を再生せず、拒否では p の1回だけ、それ以外（残枠1など）は計上どおり。
        replay_ok &= (
            replays["width1"] == stats["width1_replays_reject"] + stats["width1_replays_other"]
            and stats["width1_replays_reject"] == stats["rejects"]
            and replays["width2"] == stats["proposed"]
            and replays["restore"] == stats["restores"] == stats["rejects"] + stats["eos_restores"]
            and stats["full_accepts"] > 0 and stats["rejects"] > 0
        )
    total = {k: sum(p[k] for p in acceptance["prompts"]) for k in ("proposed", "accepted", "cycles", "new_tokens")}
    acceptance["total"] = total
    acceptance["acceptance_rate"] = total["accepted"] / total["proposed"]
    acceptance["tokens_per_cycle"] = total["new_tokens"] / total["cycles"]
    acceptance["definition"] = ("acceptance_rate = accepted/proposed; tokens_per_cycle = new_tokens/cycles, "
                                "new_tokens excludes the prefill's first committed token and EOS padding; "
                                "width-1 final cycles are included in cycles")
    result["acceptance"] = acceptance
    checks["replay_counts_full_accept_zero_reject_p_only"] = {
        "pass": replay_ok,
        "per_prompt": [{"id": p["id"], "graph_replays": p["graph_replays"],
                        "full_accepts": p["counters"]["full_accepts"], "rejects": p["counters"]["rejects"],
                        "width1_replays_reject": p["counters"]["width1_replays_reject"],
                        "width1_replays_other": p["counters"]["width1_replays_other"]}
                       for p in acceptance["prompts"]],
    }

    first_id, first_ids = prompts[0]
    ref0 = references[first_id]

    # 注入した argmax 不一致 → 逐次救済。
    m._SPEC_OPTIONS["inject_mismatch"] = 3
    try:
        out, stats, _ = run(first_ids, gen_len, True)
    finally:
        m._SPEC_OPTIONS["inject_mismatch"] = 0
    cmp = compare(ref0, out)
    checks["injected_argmax_mismatch_rescue"] = {
        "pass": cmp["token_match_rate"] == 1.0 and stats["sequential_rechecks"] == 3
        and stats["argmax_mismatches"] == 3, **cmp, "counters": stats}

    # 照合モード: 行別 argmax、受理後の継続状態、18層 conv/recurrent・6層有効 KV・共有ビューの復元。
    m._SPEC_OPTIONS["audit"] = True
    audit = []
    try:
        for pid, ids in prompts:
            out, stats, _ = run(ids, gen_len, True)
            audit.append({"id": pid, **compare(references[pid], out), "counters": stats})
    finally:
        m._SPEC_OPTIONS["audit"] = False
    checks["audit_mode_rows_state_restore"] = {
        "pass": all(a["token_match_rate"] == 1.0 and a["counters"]["audit_cycles"] > 0
                    and a["counters"]["audit_row_mismatches"] == 0
                    and a["counters"]["audit_state_mismatches"] == 0
                    and a["counters"]["audit_restore_mismatches"] == 0 for a in audit),
        "prompts": audit}

    # EOS: 参照列の位置0/5/40、受理された候補そのもの、受理直後の追加トークン。
    ref_list = ref0[0].tolist()
    positions = acceptance["prompts"][0]["accepted_positions"]
    eos_cases = {f"ref_pos_{k}": k for k in (0, 5, 40)}
    for k in positions:
        if ref_list[k] not in ref_list[:k]:
            eos_cases.setdefault("accepted_draft_is_eos", k)
        if k + 1 < gen_len and ref_list[k + 1] not in ref_list[:k + 1]:
            eos_cases.setdefault("bonus_after_accept_is_eos", k + 1)
    eos_results = {}
    for name, k in eos_cases.items():
        eos = ref_list[k]
        ref, _, _ = run(first_ids, gen_len, False, eos=eos)
        out, stats, _ = run(first_ids, gen_len, True, eos=eos)
        eos_results[name] = {"position": k, "eos_token_id": eos, **compare(ref, out), "counters": stats}
    checks["eos"] = {
        "pass": all(r["token_match_rate"] == 1.0 for r in eos_results.values())
        and eos_results.get("accepted_draft_is_eos", {}).get("counters", {}).get("eos_restores", 0) >= 1,
        "cases": eos_results}

    # 上限（8192 と残枠1）と生成長1。
    limits = {}
    for length, steps in ((8190, 2), (8189, 3), (8128, 64), (7, 2), (7, 3), (16, 1)):
        ids = random_ids(length)
        ref, _, _ = run(ids, steps, False)
        out, stats, _ = run(ids, steps, True)
        limits[f"L{length}_S{steps}"] = {**compare(ref, out), "counters": stats}
    checks["limits"] = {"pass": all(r["token_match_rate"] == 1.0 and r["shape_match"] for r in limits.values()),
                        "cases": limits}

    # 同一モデルの繰り返し呼び出し（間に別長・非投機を挟む）。
    a, _, _ = run(first_ids, gen_len, True)
    run(random_ids(16), 8, True)
    run(first_ids, gen_len, False)
    b, _, _ = run(first_ids, gen_len, True)
    checks["repeated_calls_same_model"] = {"pass": torch.equal(a, b) and torch.equal(a, ref0),
                                           "identical": torch.equal(a, b)}

    # 復元可能な試行失敗 → 開始状態へ復元し幅1で継続。
    m._SPEC_OPTIONS["inject_failure_cycle"] = 1
    try:
        out, stats, _ = run(first_ids, gen_len, True)
    finally:
        m._SPEC_OPTIONS["inject_failure_cycle"] = None
    cmp = compare(ref0, out)
    checks["injected_trial_failure"] = {
        "pass": cmp["token_match_rate"] == 1.0 and stats["fallbacks"] == 1 and stats["restores"] >= 1,
        **cmp, "counters": stats}

    # overflow → 全語彙 eager 経路へのフォールバック。
    m._SPEC_OPTIONS["inject_overflow_cycle"] = 2
    try:
        out, stats, _ = run(first_ids, gen_len, True)
    finally:
        m._SPEC_OPTIONS["inject_overflow_cycle"] = None
    with torch.inference_mode():
        eager = m._decode(model, None, first_ids.clone(), gen_len, None, False)
    cmp = compare(eager, out)
    checks["injected_overflow_fallback"] = {
        "pass": cmp["token_match_rate"] == 1.0 and stats.get("overflow_fallbacks") == 1, **cmp, "counters": stats}

    # return_logits=True は有効時も従来経路（投機カウンタが動かない）。
    os.environ["QWEN_SPEC_ENABLE"] = "0"
    ids0, logits0 = decode(model, first_ids.clone(), 8, eos_token_id=None, return_logits=True)
    calls = m._SPEC_TOTALS.get("calls", 0)
    os.environ["QWEN_SPEC_ENABLE"] = "1"
    ids1, logits1 = decode(model, first_ids.clone(), 8, eos_token_id=None, return_logits=True)
    checks["return_logits_uses_existing_path"] = {
        "pass": torch.equal(ids0, ids1) and torch.equal(logits0, logits1) and m._SPEC_TOTALS.get("calls", 0) == calls}
    result["aux_checks"] = checks

    if want_profile:
        # 同じ自然文条件（ホールドアウト4件・各 gen_len）で CUDA Event 区間を記録する。
        os.environ["QWEN_SPEC_ENABLE"] = "1"
        for _, ids in prompts:
            decode(model, ids.clone(), gen_len)
        m._SPEC_PROFILE.clear()
        m._SPEC_OPTIONS["profile"] = True
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            for _ in range(PROFILE_REPEATS):
                for _, ids in prompts:
                    decode(model, ids.clone(), gen_len)
        finally:
            m._SPEC_OPTIONS["profile"] = False
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - started) * 1e3
        records = list(m._SPEC_PROFILE)
        full = [t for kind, t in records if kind == "full_accept"]
        restore = [t for kind, t in records if kind == "restore"]
        draft = sum(t[0] for _, t in records)
        verify = sum(t[1] for _, t in records)
        wait = sum(t[2] for t in restore)
        rollback = sum(t[3] for t in restore)
        # 参考: 幅1 graph と幅2 graph 単体の再生時間（固定状態のまま連続再生、結果は使わない）。
        state = next(iter(model.__dict__["_qwen_backbone_static"].values()))
        graph1 = getattr(state.graph, "graph", state.graph)
        graph2 = getattr(state.graph2, "graph", state.graph2)
        restore_graph = getattr(state.restore_graph, "graph", state.restore_graph)

        def timed(fn, n=50):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            fn()
            start.record()
            for _ in range(n):
                fn()
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / n

        def width2_once():
            state.pos_buf.fill_(64)
            graph2.replay()

        def width1_once():
            state.pos_buf.fill_(64)
            graph1.replay()

        state.head.cursor.zero_()
        g1 = timed(width1_once)
        state.head.cursor.zero_()
        g2 = timed(width2_once)
        gr = timed(restore_graph.replay)
        trials = len(records)
        result["profile"] = {
            "condition": f"holdout 4 prompts x {gen_len} tokens, eos_token_id=None, {PROFILE_REPEATS} repeats after 1 warmup pass, QWEN_SPEC_ENABLE path with profile events",
            "samples": {"width2_trials": trials, "full_accept_cycles": len(full), "restore_cycles": len(restore)},
            "totals_ms": {"draft": draft, "verify": verify, "decision_wait": wait, "rollback": rollback,
                          "synchronized_wall": wall_ms},
            "draft_ms": draft / trials, "verify_ms": verify / trials,
            "rollback_ms": rollback / len(restore) if restore else 0.0,
            "decision_wait_ms_per_restore_cycle": wait / len(restore) if restore else 0.0,
            "per_trial_mean_ms": {"draft": draft / trials, "verify": verify / trials},
            "per_restore_cycle_mean_ms": {"rollback": rollback / len(restore) if restore else 0.0},
            "unattributed_wall_ms": wall_ms - (draft + verify + wait + rollback),
            "unattributed_note": "synchronized wall minus summed intervals: prefill, MTP prefill, width-1 final cycles, "
                                 "host gaps between cycles (incl. the per-cycle trial_out readback sync) and result assembly",
            "standalone_graph_ms": {"width1_step": g1, "width2_trial": g2, "restore": gr},
            "boundaries": "draft: cycle start -> after MTP + candidate argmax written to input2; verify: width-2 graph "
                          "(fixed-side save + 2 rows + 2 head rows); decision_wait: after verify -> before restore "
                          "(host readback/sync); rollback: restore graph + width-1 replays of the committed prefix",
        }
        result["profile"]["median_draft_ms"] = statistics.median(t[0] for _, t in records)
        result["profile"]["median_verify_ms"] = statistics.median(t[1] for _, t in records)
    Path(out_path).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 計測（親）

def measure():
    venv = find_qwen_venv()
    session = uuid.uuid4().hex
    candidate = TASK_DIR / "initial.py"
    candidate_sha = sha256(candidate)
    evidence = {
        "task": "T1: Phase 2 fixed-backbone width-2 verification for MTP depth-1 speculative decoding",
        "measurement_session_id": session,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate": "task/qwen_spec/initial.py",
        "candidate_sha256": candidate_sha,
        "base_commit": BASE_COMMIT,
        "python_environment": "task/qwen/.venv interpreter via launcher (sys.prefix -> task/qwen_spec/.venv path, "
                              "HF_HOME -> task/qwen/.venv/hf-home, HF_HUB_OFFLINE=1); nothing created in the worktree",
        "execution_order": [],
        "official_evaluate": [],
    }
    with tempfile.TemporaryDirectory(prefix="qwen_spec_phase2_") as tmp:
        for mode in ("0", "1"):
            results = Path(tmp) / f"spec{mode}"
            cmd = wrapped(venv, TASK_DIR / "evaluate.py", "--program_path", candidate, "--results_dir", results)
            env = dict(os.environ, QWEN_SPEC_ENABLE=mode)
            evidence["execution_order"].append(f"official_evaluate QWEN_SPEC_ENABLE={mode}")
            started = time.time()
            proc = subprocess.run(cmd, env=env, cwd=ROOT, capture_output=True, text=True)
            entry = {
                "QWEN_SPEC_ENABLE": mode,
                "command": f"QWEN_SPEC_ENABLE={mode} {venv}/bin/python -B -c <launcher> {venv}/hf-home "
                           f"task/qwen_spec/.venv task/qwen_spec/evaluate.py --program_path task/qwen_spec/initial.py "
                           f"--results_dir <tmpdir>/spec{mode}",
                "exit_code": proc.returncode,
                "wall_s": time.time() - started,
                "stdout_tail": proc.stdout.splitlines()[-12:],
                "stderr_tail": [l for l in proc.stderr.splitlines() if "Warning" not in l][-8:],
            }
            for name in ("correct.json", "metrics.json"):
                path = results / name
                entry[name.removesuffix(".json")] = (json.loads(path.read_text()) if path.exists() else None)
            evidence["official_evaluate"].append(entry)
            print(f"official QWEN_SPEC_ENABLE={mode}: exit={proc.returncode} "
                  f"{entry['metrics'] and entry['metrics']['public']['decode_tok_s']}", flush=True)
        off, on = evidence["official_evaluate"]
        correct_both = all(e["exit_code"] == 0 and e["correct"] and e["correct"]["correct"] for e in (off, on))
        speed_off = off["metrics"]["public"]["decode_tok_s"] if off["metrics"] else 0.0
        speed_on = on["metrics"]["public"]["decode_tok_s"] if on["metrics"] else 0.0
        faster = speed_on > speed_off
        inner_out = Path(tmp) / "inner.json"
        want_profile = correct_both and not faster
        evidence["execution_order"].append(
            "inner: boundary 13 cells, acceptance pass, aux checks" + (", profile" if want_profile else ""))
        proc = subprocess.run(wrapped(venv, Path(__file__).resolve(), "--inner", inner_out,
                                      "--profile", "1" if want_profile else "0"),
                              cwd=ROOT, capture_output=True, text=True)
        if proc.returncode != 0 or not inner_out.exists():
            print(proc.stdout[-4000:], proc.stderr[-6000:])
            evidence["inner_error"] = {"exit_code": proc.returncode, "stderr_tail": proc.stderr.splitlines()[-20:]}
            inner = {}
        else:
            inner = json.loads(inner_out.read_text(encoding="utf-8"))
    evidence.update(inner)
    if inner and inner["environment"]["candidate_sha256"] != candidate_sha:
        raise SystemExit("candidate changed during the measurement session")
    cells = inner.get("boundary_suite", [])
    cells_ok = len(cells) == 13 and all(c["token_match_rate"] == 1.0 and c["shape_match"] for c in cells)
    evidence["decode_tok_s"] = {"non_speculative": speed_off, "speculative": speed_on,
                                "source": "official evaluate.py public.decode_tok_s, same session"}
    evidence["phase_criteria"] = {"boundary_13_cells_all_1.0": cells_ok, "official_correct_both": correct_both,
                                  "speculative_strictly_faster": faster}
    evidence["phase_passed"] = bool(cells_ok and correct_both and faster)
    if "profile" in evidence:
        evidence["bottleneck"] = bottleneck(evidence)
    evidence["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    EVIDENCE.write_text(redact(json.dumps(evidence, indent=1, ensure_ascii=False), venv) + "\n", encoding="utf-8")
    print(json.dumps({"phase_passed": evidence["phase_passed"], **evidence["phase_criteria"],
                      "decode_tok_s": evidence["decode_tok_s"]}, indent=1))


def redact(text, venv):
    """証跡に端末固有の絶対パスを残さない（作業コピーは <worktree>、既存 venv は <qwen_venv>）。"""
    return text.replace(str(venv), "<qwen_venv>").replace(str(ROOT), "<worktree>")


def bottleneck(evidence):
    prof = evidence["profile"]
    acc = evidence["acceptance"]
    step = prof["standalone_graph_ms"]["width1_step"]
    width2 = prof["standalone_graph_ms"]["width2_trial"]
    rate = acc["acceptance_rate"]
    # 1試行あたりの期待確定数（全受理2、拒否1）と、試行あたりの期待コスト。
    tokens = 1 + rate
    cost = prof["draft_ms"] + prof["verify_ms"] + (1 - rate) * (prof["rollback_ms"] + prof["decision_wait_ms_per_restore_cycle"])
    return {
        "estimate": "width2_verify_rowwise_cost",
        "reasoning": [
            f"The width-2 graph costs {width2:.3f} ms standalone vs {step:.3f} ms for one width-1 step "
            f"(ratio {width2 / step:.2f}): every row re-runs the same-shape GEMV/conv/DeltaNet/SDPA/head kernels, "
            "so the weights are streamed twice and nothing is amortized across the two rows.",
            f"Per trial the measured mean is draft {prof['draft_ms']:.3f} ms + verify {prof['verify_ms']:.3f} ms; "
            f"rejections add rollback {prof['rollback_ms']:.3f} ms (restore + one width-1 replay).",
            f"With acceptance {rate:.4f} a trial yields {tokens:.3f} tokens for about {cost:.3f} ms "
            f"= {cost / tokens:.3f} ms/token, above the {step:.3f} ms/token of the plain width-1 graph.",
            "Even with zero draft cost the row-wise verify alone costs about width2/(1+rate) ms/token, "
            f"= {width2 / tokens:.3f} ms/token, so the exact row-wise width-2 design cannot beat width 1 at this acceptance rate; "
            "the eager MTP draft (launch-bound one-layer module + full-vocab GEMV) is the second contributor.",
        ],
        "expected_ms_per_token": cost / tokens,
        "width1_ms_per_token": step,
    }


# ---------------------------------------------------------------- 証跡検査（GPU 不使用）

def check_evidence():
    errors = []

    def need(cond, message):
        if not cond:
            errors.append(message)

    for name in ("initial.py", "verify_phase2.py"):
        try:
            ast.parse((TASK_DIR / name).read_text(encoding="utf-8"))
        except SyntaxError as exc:
            errors.append(f"syntax error in {name}: {exc}")
    diff = subprocess.run(["git", "diff", "--quiet", BASE_COMMIT, "--", *PROTECTED], cwd=ROOT)
    need(diff.returncode == 0, "protected files differ from the base commit")
    base_initial = subprocess.run(["git", "show", f"{BASE_COMMIT}:task/qwen_spec/initial.py"],
                                  cwd=ROOT, capture_output=True).stdout

    def outside(data):
        start, end = data.index(b"# EVOLVE-BLOCK-START"), data.index(b"# EVOLVE-BLOCK-END")
        return data[:start], data[end:]

    try:
        need(outside(base_initial) == outside((TASK_DIR / "initial.py").read_bytes()),
             "initial.py changed outside the EVOLVE-BLOCK")
    except ValueError:
        errors.append("EVOLVE-BLOCK markers missing")
    if not EVIDENCE.exists():
        print("FAIL: SPEC_IMPL2.json is missing")
        return 1
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    need(ev.get("candidate_sha256") == sha256(TASK_DIR / "initial.py"), "candidate SHA-256 mismatch")
    need(ev.get("environment", {}).get("candidate_sha256") == ev.get("candidate_sha256"),
         "inner measurement used a different candidate")
    need(ev.get("environment", {}).get("model_revision") == MODEL_REVISION, "model revision mismatch")
    for key in ("measurement_session_id", "execution_order"):
        need(bool(ev.get(key)), f"missing {key}")
    for key in ("gpu", "cuda", "torch", "transformers"):
        need(bool(ev.get("environment", {}).get(key)), f"missing environment.{key}")

    cells = ev.get("boundary_suite", [])
    need(sorted((c["input_length"], c["generation_length"]) for c in cells) == sorted(CELLS),
         "boundary cell set mismatch")
    cells_ok = True
    for c in cells:
        steps = c["generation_length"]
        ok = (c["shape_match"] and c["spec_shape"] == [1, steps] and c["nonspec_shape"] == [1, steps]
              and c["compared_tokens"] == steps and 0 <= c["matched_tokens"] <= steps
              and math.isclose(c["token_match_rate"], c["matched_tokens"] / steps)
              and isinstance(c.get("spec_counters"), dict))
        need(ok, f"boundary cell {c['input_length']}x{steps} is inconsistent")
        cells_ok &= ok and c["matched_tokens"] == steps

    checks = ev.get("aux_checks", {})
    for name in ("replay_counts_full_accept_zero_reject_p_only", "injected_argmax_mismatch_rescue",
                 "audit_mode_rows_state_restore", "eos", "limits", "repeated_calls_same_model",
                 "injected_trial_failure", "injected_overflow_fallback", "return_logits_uses_existing_path"):
        need(name in checks and isinstance(checks[name].get("pass"), bool), f"aux check {name} missing")
    aux_ok = all(checks.get(name, {}).get("pass") is True for name in checks)
    for name, value in checks.items():
        need(value.get("pass") is True, f"aux check {name} did not pass")

    acc = ev.get("acceptance", {})
    prompts = acc.get("prompts", [])
    holdout = json.loads((TASK_DIR / "prompts_holdout.json").read_text(encoding="utf-8"))
    need([p["id"] for p in prompts] == [p["id"] for p in holdout["prompts"]], "acceptance prompts mismatch")
    if prompts:
        total = {k: sum(p[k] for p in prompts) for k in ("proposed", "accepted", "cycles", "new_tokens")}
        need(total == acc.get("total"), "acceptance totals mismatch")
        need(math.isclose(acc["acceptance_rate"], total["accepted"] / total["proposed"]), "acceptance_rate mismatch")
        need(math.isclose(acc["tokens_per_cycle"], total["new_tokens"] / total["cycles"]), "tokens_per_cycle mismatch")
        need(all(p["new_tokens"] == holdout["max_new_tokens"] - 1 for p in prompts), "new_tokens mismatch")

    runs = ev.get("official_evaluate", [])
    need([r.get("QWEN_SPEC_ENABLE") for r in runs] == ["0", "1"], "official runs must be QWEN_SPEC_ENABLE=0 then 1")
    correct_both = len(runs) == 2 and all(
        r.get("exit_code") == 0 and (r.get("correct") or {}).get("correct") is True for r in runs)
    speeds = [((r.get("metrics") or {}).get("public") or {}).get("decode_tok_s", 0.0) for r in runs]
    need(len(speeds) == 2 and ev.get("decode_tok_s", {}).get("non_speculative") == speeds[0]
         and ev.get("decode_tok_s", {}).get("speculative") == speeds[1], "decode_tok_s does not match official runs")
    faster = len(speeds) == 2 and speeds[1] > speeds[0]
    expected = bool(cells_ok and correct_both and faster)
    need(ev.get("phase_passed") is expected, f"phase_passed should be {expected}")
    if cells_ok and correct_both and not faster:
        prof = ev.get("profile", {})
        for key in ("draft_ms", "verify_ms", "rollback_ms", "samples", "totals_ms"):
            need(key in prof, f"profile.{key} missing")
        need(bool(ev.get("bottleneck")), "bottleneck estimate missing")
        followup = (ROOT / "FOLLOWUP.md").read_text(encoding="utf-8")
        need("SPEC_IMPL2.json" in followup and "Phase 2" in followup, "FOLLOWUP.md lacks the Phase 2 record")
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print(f"OK: evidence consistent (phase_passed={ev['phase_passed']}, aux_ok={aux_ok}, "
          f"speeds off/on={speeds[0]:.3f}/{speeds[1]:.3f})")
    return 0


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--measure", action="store_true")
    group.add_argument("--check-evidence", action="store_true")
    group.add_argument("--inner", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--profile", default="0", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_evidence:
        sys.exit(check_evidence())
    if args.inner:
        import torch
        with torch.inference_mode():
            _inner(args.inner, args.profile == "1")
        return
    measure()


if __name__ == "__main__":
    main()
