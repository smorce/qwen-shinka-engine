"""prefill 監査（CPU・標準ライブラリのみ、計測もファイル書き込みもしない）。

  python3 -B task/qwen_prefill/prefill_verify.py verify-profile
  python3 -B task/qwen_prefill/prefill_verify.py verify-final

verify-profile: コピーのバイト一致、Python の構文、PREFILL_PROFILE.json の証跡
                （有限性・入力長・入力ハッシュ・サンプル数・中央値の再計算・内訳または測定不能理由）。
verify-final:   上記に加え PREFILL_IMPL.json の種・候補ソースハッシュ、基準セッション、入力・参照の
                同一性、各測定と境界チェックの証跡、凍結閾値を検証し、生サンプルから合否を再計算する。
                outcome="profile_limit" は両長さのプロフィールと要求を下回る根拠付き上限があり、
                initial.py が種と同一の場合に限り受理する。
失敗時は英語のエラーを出して非ゼロで終了する。
"""

import ast
import datetime
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[1]
PROFILE_PATH = TASK_DIR / "PREFILL_PROFILE.json"
IMPL_PATH = TASK_DIR / "PREFILL_IMPL.json"
SEED_PATH = REPO_ROOT / "task" / "qwen_quant" / "initial.py"
PROTOCOL_PATH = REPO_ROOT / "task" / "qwen_quant" / "QUANT_PROTOCOL.json"
COPIES = {
    "evaluate.py": REPO_ROOT / "task" / "qwen_backbone" / "evaluate.py",
    "prompts_evolve.json": REPO_ROOT / "task" / "qwen_backbone" / "prompts_evolve.json",
    "prompts_holdout.json": REPO_ROOT / "task" / "qwen_backbone" / "prompts_holdout.json",
}
PY_FILES = ("evaluate.py", "initial.py", "prefill_bench.py", "prefill_verify.py")
LENGTHS = (512, 4096)
MIN_SAMPLES = 5
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
THRESHOLDS = {
    "min_reduction_512": 0.15,
    "min_reduction_4096": 0.10,
    "max_exp_ce_delta": 1.005,
    "min_argmax_agreement_vs_seed": 0.99,
    "generated_ids_exact_both_modes": True,
    "min_replica_median_tok_s": 170.0,
}
REGIONS = ("self_attention", "deltanet", "ffn", "other")
REL_TOL = 1e-9


class Fail(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Fail(msg)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, sort_keys=False)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


def load_json(path):
    need(path.exists(), f"missing file: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          parse_constant=lambda c: (_ for _ in ()).throw(Fail(f"{path.name}: non-finite {c}")))
    except json.JSONDecodeError as exc:
        raise Fail(f"{path.name}: invalid JSON ({exc})")


def finite_list(xs, what, min_n=MIN_SAMPLES, positive=True):
    need(isinstance(xs, list) and len(xs) >= min_n, f"{what}: expected >= {min_n} samples")
    for x in xs:
        need(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x),
             f"{what}: non-finite sample {x!r}")
        if positive:
            need(x > 0, f"{what}: non-positive sample {x!r}")
    return xs


def close(a, b, what):
    need(isinstance(a, (int, float)) and math.isfinite(a), f"{what}: recorded value not finite")
    need(abs(a - b) <= REL_TOL * max(1.0, abs(b)), f"{what}: recorded {a!r} != recomputed {b!r}")


def check_copies(require_seed_initial):
    for name, src in COPIES.items():
        dst = TASK_DIR / name
        need(dst.exists(), f"missing copy: {name}")
        need(dst.read_bytes() == src.read_bytes(), f"copy differs from source: {name}")
    if require_seed_initial:
        need((TASK_DIR / "initial.py").read_bytes() == SEED_PATH.read_bytes(),
             "initial.py differs from task/qwen_quant/initial.py")


def check_syntax():
    for name in PY_FILES:
        path = TASK_DIR / name
        need(path.exists(), f"missing Python file: {name}")
        try:
            ast.parse(path.read_bytes(), filename=str(path))
        except SyntaxError as exc:
            raise Fail(f"syntax error in {name}: {exc}")


def check_profile(profile):
    need(profile.get("kind") == "seed_prefill_profile", "profile: wrong kind")
    need(profile.get("seed_sha256") == sha256_file(SEED_PATH),
         "profile: seed_sha256 does not match task/qwen_quant/initial.py")
    for name, src in {**COPIES, "initial.py": SEED_PATH}.items():
        rec = profile.get("copies", {}).get(name, {})
        need(rec.get("sha256") == sha256_file(src), f"profile: copy hash mismatch for {name}")
    env = profile.get("environment", {})
    need(env.get("model_revision") == MODEL_REVISION, "profile: model revision mismatch")
    need(env.get("tf32_matmul") is False, "profile: TF32 matmul was not disabled")
    need(env.get("hf_hub_offline") == "1", "profile: HF_HUB_OFFLINE was not 1")
    need(env.get("qwen_backbone_int8") == "1", "profile: QWEN_BACKBONE_INT8 was not 1")
    need(env.get("dtype") == "torch.bfloat16", "profile: model dtype is not BF16")
    need(profile.get("frozen_thresholds") == THRESHOLDS, "profile: frozen thresholds differ")
    for key in ("created_utc", "deadline_utc"):
        parse_time(profile.get(key), f"profile.{key}")
    lengths = profile.get("lengths", {})
    need(sorted(lengths) == sorted(str(n) for n in LENGTHS), "profile: expected lengths 512 and 4096")
    for n in LENGTHS:
        e = lengths[str(n)]
        w = f"profile[{n}]"
        ids = e.get("input_ids")
        need(isinstance(ids, list) and len(ids) == n and e.get("input_tokens") == n,
             f"{w}: input length is not {n}")
        need(all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids),
             f"{w}: invalid token ids")
        need(sha256_json(ids) == e.get("input_ids_sha256"), f"{w}: input hash mismatch")
        pre = e["prefill"]
        ev = finite_list(pre.get("event_s"), f"{w}.prefill.event_s")
        wa = finite_list(pre.get("wall_s"), f"{w}.prefill.wall_s")
        need(len(ev) == len(wa), f"{w}: wall/event sample counts differ")
        close(pre.get("median_event_s"), statistics.median(ev), f"{w}.prefill.median_event_s")
        close(pre.get("median_wall_s"), statistics.median(wa), f"{w}.prefill.median_wall_s")
        tt = finite_list(e["ttft"].get("wall_s"), f"{w}.ttft.wall_s")
        close(e["ttft"].get("median_wall_s"), statistics.median(tt), f"{w}.ttft.median_wall_s")
        prof = e.get("profile", {})
        samples = prof.get("samples")
        need(isinstance(samples, list) and len(samples) >= MIN_SAMPLES, f"{w}: too few profile samples")
        for i, s in enumerate(samples):
            regs = s.get("regions_s", {})
            need(sorted(regs) == sorted(REGIONS), f"{w}.profile[{i}]: missing regions")
            vals = finite_list([regs[r] for r in REGIONS], f"{w}.profile[{i}].regions",
                               min_n=4, positive=False)
            tot = finite_list([s.get("hooked_event_total_s")], f"{w}.profile[{i}].total", min_n=1)[0]
            close(sum(vals), tot, f"{w}.profile[{i}]: regions do not sum to total")
            for r in ("self_attention", "deltanet", "ffn"):
                need(regs[r] > 0, f"{w}.profile[{i}]: region {r} not positive")
        med = prof.get("median_regions_s", {})
        for r in REGIONS:
            close(med.get(r), statistics.median([s["regions_s"][r] for s in samples]),
                  f"{w}.median_regions_s.{r}")
        trace = prof.get("gpu_trace", {})
        need(trace.get("available") is True or (isinstance(trace.get("reason"), str)
                                               and trace["reason"].strip()),
             f"{w}: GPU trace neither available nor explained")
        need("hook_overhead_s" in prof and math.isfinite(prof["hook_overhead_s"]),
             f"{w}: hook overhead not recorded")
    need(isinstance(profile.get("method", {}).get("breakdown"), str), "profile: method missing")
    cands = profile.get("candidates", {})
    need(cands.get("per_candidate"), "profile: per-candidate bounds missing")
    for name, c in cands["per_candidate"].items():
        need(c.get("regions") and set(c["regions"]) <= set(REGIONS), f"candidate {name}: bad regions")
        for n in LENGTHS:
            regs = lengths[str(n)]["profile"]["median_regions_s"]
            base = lengths[str(n)]["prefill"]["median_event_s"]
            rec = c[str(n)]
            close(rec["upper_bound_s"], sum(max(0.0, regs[r]) for r in c["regions"]),
                  f"candidate {name}[{n}].upper_bound_s")
            close(rec["required_s"], THRESHOLDS[f"min_reduction_{n}"] * base,
                  f"candidate {name}[{n}].required_s")
    for n in LENGTHS:
        a = cands["all_candidates"][str(n)]
        regs = lengths[str(n)]["profile"]["median_regions_s"]
        close(a["upper_bound_s"], sum(max(0.0, v) for v in regs.values()),
              f"all_candidates[{n}].upper_bound_s")
    return lengths


def parse_time(value, what):
    need(isinstance(value, str), f"{what}: missing timestamp")
    try:
        t = datetime.datetime.fromisoformat(value)
    except ValueError:
        raise Fail(f"{what}: invalid timestamp")
    need(t.tzinfo is not None, f"{what}: timestamp without timezone")
    return t


def verify_profile():
    check_copies(require_seed_initial=False)
    check_syntax()
    check_profile(load_json(PROFILE_PATH))


def stop_rationale_ok(profile):
    """少なくとも片方の長さで、全候補の上限（＋計測誤差）が必要短縮量を下回る根拠があるか。"""
    rat = profile.get("candidates", {}).get("stop_rationale")
    if not rat:
        return False
    hits = []
    for n in LENGTHS:
        a = profile["candidates"]["all_candidates"][str(n)]
        ev = profile["lengths"][str(n)]["prefill"]["event_s"]
        err = max(ev) - min(ev)
        base = statistics.median(ev)
        bound = a["upper_bound_s"] - a.get("non_target_cost_lower_bound_s", 0.0)
        if bound + err < THRESHOLDS[f"min_reduction_{n}"] * base:
            hits.append(str(n))
    return bool(hits) and sorted(hits) == sorted(rat.get("lengths_below_requirement", []))


def verify_final():
    check_copies(require_seed_initial=False)
    check_syntax()
    profile = load_json(PROFILE_PATH)
    check_profile(profile)
    deadline = parse_time(profile["deadline_utc"], "profile.deadline_utc")
    impl = load_json(IMPL_PATH)
    outcome = impl.get("outcome")
    if outcome == "profile_limit":
        need((TASK_DIR / "initial.py").read_bytes() == SEED_PATH.read_bytes(),
             "profile_limit requires initial.py identical to the seed")
        need(stop_rationale_ok(profile),
             "profile_limit requires a bound below the requirement for at least one length")
        need(datetime.datetime.now(datetime.timezone.utc) <= deadline or
             parse_time(impl.get("decided_utc"), "impl.decided_utc") <= deadline,
             "profile_limit decided after the deadline")
        print("verify-final: OK (profile_limit accepted)")
        return
    need(outcome == "measured", f"unknown outcome {outcome!r}")
    need(impl.get("kind") == "prefill_measure", "impl: wrong kind")
    measured = parse_time(impl.get("measured_utc"), "impl.measured_utc")
    need(measured <= deadline, "measurement finished after the deadline")
    need(parse_time(impl.get("measured_started_utc"), "impl.measured_started_utc")
         >= parse_time(profile["created_utc"], "profile.created_utc"),
         "measurement predates the profile")
    need(impl.get("seed_sha256") == sha256_file(SEED_PATH), "impl: seed source hash mismatch")
    need(impl.get("candidate_sha256") == sha256_file(TASK_DIR / "initial.py"),
         "impl: measured candidate differs from task/qwen_prefill/initial.py")
    need(impl.get("candidate_sha256") != impl.get("seed_sha256"),
         "impl: candidate is identical to the seed")
    need(impl.get("profile_sha256") == sha256_file(PROFILE_PATH), "impl: profile hash mismatch")
    need(isinstance(impl.get("session_id"), str) and impl["session_id"], "impl: no session id")
    need(impl.get("thresholds") == THRESHOLDS, "impl: thresholds differ from the frozen ones")
    env, penv = impl.get("environment", {}), profile["environment"]
    for k in ("device", "torch", "transformers", "triton", "model_revision", "dtype",
              "python", "hostname_hash"):
        need(env.get(k) == penv.get(k), f"impl: environment {k} differs from the profile session")
    for k, v in (("tf32_matmul", False), ("hf_hub_offline", "1"), ("qwen_backbone_int8", "1")):
        need(env.get(k) == v, f"impl: environment {k} != {v!r}")

    # 計時（生サンプルから再計算）
    timing = impl.get("timing", {})
    reductions = {}
    for n in LENGTHS:
        t = timing.get(str(n), {})
        w = f"timing[{n}]"
        need(t.get("input_tokens") == n, f"{w}: input length mismatch")
        need(t.get("input_ids_sha256") == profile["lengths"][str(n)]["input_ids_sha256"],
             f"{w}: input differs from the profiled input")
        pairs = t.get("prefill_pairs", [])
        need(len(pairs) >= MIN_SAMPLES, f"{w}: fewer than 5 prefill pairs")
        orders = [tuple(p.get("order", [])) for p in pairs]
        need(all(sorted(o) == ["candidate", "seed"] for o in orders), f"{w}: bad pair order")
        need(all(orders[i] != orders[i + 1] for i in range(len(orders) - 1)),
             f"{w}: pair order does not alternate")
        s = finite_list([p.get("seed_event_s") for p in pairs], f"{w}.seed_event_s")
        c = finite_list([p.get("candidate_event_s") for p in pairs], f"{w}.candidate_event_s")
        finite_list([p.get("seed_wall_s") for p in pairs], f"{w}.seed_wall_s")
        finite_list([p.get("candidate_wall_s") for p in pairs], f"{w}.candidate_wall_s")
        red = 1 - statistics.median(c) / statistics.median(s)
        close(t.get("reduction"), red, f"{w}.reduction")
        reductions[n] = red
        tp = t.get("ttft_pairs", [])
        need(len(tp) >= MIN_SAMPLES, f"{w}: fewer than 5 TTFT pairs")
        need(all(tuple(p.get("order", [])) in (("seed", "candidate"), ("candidate", "seed"))
                 for p in tp), f"{w}: bad TTFT order")
        finite_list([p.get("seed_wall_s") for p in tp], f"{w}.ttft seed")
        finite_list([p.get("candidate_wall_s") for p in tp], f"{w}.ttft candidate")
        need(all(p.get("seed_token") == p.get("candidate_token") for p in tp),
             f"{w}: first token differs between seed and candidate")
        need(red >= THRESHOLDS[f"min_reduction_{n}"],
             f"{w}: prefill reduction {red:.4f} below {THRESHOLDS[f'min_reduction_{n}']}")

    # replica
    rep = impl.get("replica", {})
    for name in ("seed", "candidate"):
        r = rep.get(name, {})
        runs = r.get("runs", [])
        need(len(runs) == 4 and runs[0].get("kind") == "warmup"
             and all(x.get("kind") == "timed" for x in runs[1:]), f"replica.{name}: 1+3 runs required")
        for x in runs:
            need(x.get("token_count") == 256, f"replica.{name}: token count != 256")
            need(x.get("tokens_match_expected") is True, f"replica.{name}: tokens changed")
            close(x.get("tok_s"), 256 / x["seconds"], f"replica.{name}.tok_s")
        med = statistics.median([x["tok_s"] for x in runs[1:]])
        close(r.get("median_decode_tok_s"), med, f"replica.{name}.median")
        need(r.get("modes_match") == [True] * 4, f"replica.{name}: return_logits modes differ")
    need(rep["candidate"]["median_decode_tok_s"] >= THRESHOLDS["min_replica_median_tok_s"],
         "replica: candidate median below 170 tok/s")
    need(rep["candidate"].get("generated_ids") == rep["seed"].get("generated_ids"),
         "replica: candidate generated ids differ from the seed")

    # 品質
    q = impl.get("quality", {})
    ref = q.get("reference", {})
    t2 = [r for r in load_json(PROTOCOL_PATH) if r.get("task") == "T1"
          and r.get("test_id") == "control/bf16"]
    need(len(t2) == 1, "QUANT_PROTOCOL.json: T1 control/bf16 not found")
    m = t2[0]["measurements"]
    need(ref.get("input_ids_sha256") == m["input_ids_sha256"], "quality: input ids differ from T1")
    need(ref.get("reference_ids_sha256") == m["reference"]["reference_ids_sha256"]
         == sha256_json(m["reference"]["reference_ids"]), "quality: reference ids differ from T1")
    need(ref.get("holdout_file_sha256") == sha256_file(TASK_DIR / "prompts_holdout.json"),
         "quality: holdout file differs")
    ce = {}
    for name in ("seed", "candidate"):
        r = q.get(name, {})
        per = r.get("per_prompt", [])
        need(len(per) == 4 and sum(p["scored_tokens"] for p in per) == 256,
             f"quality.{name}: expected 4 x 64 scored tokens")
        for p in per:
            need(p["first_scored_position"] == p["input_length"] - 1
                 and p["last_scored_position"] == p["input_length"] + 62,
                 f"quality.{name}: scored positions wrong for {p['id']}")
        nll = sum(p["nll_sum"] for p in per)
        close(r.get("nll_sum"), nll, f"quality.{name}.nll_sum")
        close(r.get("ce"), nll / 256, f"quality.{name}.ce")
        close(r.get("ref_argmax_agreement"), sum(p["argmax_agreement"] for p in per) / 256,
              f"quality.{name}.ref_argmax_agreement")
        need(len(r.get("argmax", [])) == 4 and all(len(a) == 64 for a in r["argmax"]),
             f"quality.{name}: argmax lists missing")
        ce[name] = nll / 256
    tf = q.get("seed_teacher_forced_check", {})
    need(tf.get("positions_equal") == [True] * 4, "quality: seed scoring positions differ "
         "from protocol_common.teacher_forced")
    need(abs(tf.get("teacher_forced_ce", math.inf) - ce["seed"]) <= 1e-6,
         "quality: seed CE differs from protocol_common.teacher_forced")
    agree = sum(x == y for a, b in zip(q["seed"]["argmax"], q["candidate"]["argmax"])
                for x, y in zip(a, b)) / 256
    close(q.get("candidate_vs_seed_argmax_agreement"), agree, "quality.agreement")
    ratio = math.exp(ce["candidate"] - ce["seed"])
    close(q.get("exp_ce_delta"), ratio, "quality.exp_ce_delta")
    need(ratio <= THRESHOLDS["max_exp_ce_delta"], f"quality: exp(CE delta) {ratio:.6f} > 1.005")
    need(agree >= THRESHOLDS["min_argmax_agreement_vs_seed"],
         f"quality: argmax agreement {agree:.4f} < 0.99")

    # 境界チェック
    ch = impl.get("checks", {})
    hb = ch.get("holdout_both_modes", {})
    for name in ("seed", "candidate"):
        need(len(hb.get(name, [])) == 4 and all(x["modes_equal"] and x["argmax_equals_tokens"]
                                                for x in hb[name]),
             f"checks.holdout_both_modes.{name} failed")
    need(hb.get("seed_equals_candidate") == [True] * 4, "checks: holdout ids differ from seed")
    for key in ("input_one_token", "context_8128_static", "context_8129_eager", "batch2"):
        c = ch.get(key, {})
        for name in ("seed", "candidate"):
            need(c.get(name, {}).get("modes_equal") is True
                 and c[name].get("argmax_equals_tokens") is True, f"checks.{key}.{name} failed")
        need(c.get("seed_equals_candidate") is True, f"checks.{key}: candidate differs from seed")
    need(ch["context_8128_static"]["candidate"].get("input_length") == 8128
         and ch["context_8129_eager"]["candidate"].get("input_length") == 8129,
         "checks: context limits wrong")
    need(ch["batch2"]["candidate"].get("ids_shape") == [2, 64], "checks.batch2: shape")
    for name in ("seed", "candidate"):
        e = ch.get("eos_fixed_width", {}).get(name, {})
        need(e.get("modes_equal") and e.get("matches_expected_fill")
             and e.get("argmax_before_eos_equal"), f"checks.eos_fixed_width.{name} failed")
        z = ch.get("zero_generation", {}).get(name, {})
        need(z.get("ok") is True and z.get("logits_shape", [None])[:2] == [1, 0],
             f"checks.zero_generation.{name} failed")
        o = ch.get("screen_overflow_and_recovery", {}).get(name, {})
        need(o.get("overflow_value_after", 0) > 64 and o.get("modes_equal")
             and o.get("argmax_equals_tokens") and o.get("eos_modes_equal")
             and o.get("static_path_restored_after"), f"checks.screen_overflow.{name} failed")
        r = ch.get("weight_swap_restored", {}).get(name, {})
        need(r.get("parameters_identical_after_decode") is True, f"checks.weight_swap.{name} failed")
        d = ch.get("int8_disabled_path", {}).get(name, {})
        need(d.get("modes_equal") is True, f"checks.int8_disabled_path.{name} failed")
    need(ch["int8_disabled_path"].get("seed_equals_candidate") is True,
         "checks.int8_disabled_path: candidate differs from seed")
    fs = ch.get("fixed_prefill_state_decode", {})
    need(fs.get("tokens_equal") is True and fs.get("logits_equal") is True,
         "checks.fixed_prefill_state_decode: decode from the same prefill state differs")
    print("verify-final: OK " + ", ".join(f"reduction_{n}={reductions[n]:.4f}" for n in LENGTHS)
          + f", exp_ce_delta={ratio:.6f}, agreement={agree:.4f}, "
          f"replica={rep['candidate']['median_decode_tok_s']:.1f} tok/s")


def main(argv):
    cmds = {"verify-profile": verify_profile, "verify-final": verify_final}
    if len(argv) != 2 or argv[1] not in cmds:
        print("usage: prefill_verify.py {verify-profile|verify-final}", file=sys.stderr)
        return 2
    try:
        cmds[argv[1]]()
    except Fail as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        print(f"ERROR: malformed evidence ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    if argv[1] == "verify-profile":
        print("verify-profile: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
