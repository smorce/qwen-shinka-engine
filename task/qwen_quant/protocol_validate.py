"""QUANT_PROTOCOL.json の検証（標準ライブラリのみ、モデルは実行しない）。

使い方: python3 -B task/qwen_quant/protocol_validate.py {t1,final}
  t1    : T1 の記録を検査する。
  final : T1 の検査を再適用し、T1 取り込みコミットの記録が保持されていることと T2 の記録を検査する。
問題があれば英語のメッセージを列挙して終了コード 1、なければ 0。
"""

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent
PROTOCOL = TASK_DIR / "QUANT_PROTOCOL.json"
HOLDOUT = TASK_DIR / "prompts_holdout.json"

FIELDS = (
    "test_id", "scheme", "targets", "exclusions", "compute_precision", "scaling_method",
    "teacher_forced_ppl", "degradation_ratio", "ce_increase", "memory", "speed",
    "first_anomalous_layer", "hypothesis", "measurements", "verdict",
)
VERDICTS = {"pass", "fail", "not_applicable", "blocked"}
FORMATS = ("int8", "fp8-e4m3fn", "fp8-e5m2")
CHECKS = ("scale", "direction", "axis", "broadcast", "max", "double-scale",
          "precision", "rounding", "save-load")
MAX_CODE = {"int8": 127.0, "fp8-e4m3fn": 448.0, "fp8-e5m2": 57344.0}
T1_REQUIRED = (
    [f"check/{f}/{c}" for f in FORMATS for c in CHECKS]
    + ["int8/full-audit", "control/bf16", "control/bf16-repeat",
       "int8/excl/deltanet", "int8/excl/attention", "int8/excl/all"]
)
CLASS_PATTERNS = {
    "attention": re.compile(r"^model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"),
    "ffn": re.compile(r"^model\.layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight$"),
    "deltanet": re.compile(
        r"^model\.layers\.\d+\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"),
}
EXCL_CLASSES = {"int8/excl/deltanet": ("deltanet",), "int8/excl/attention": ("attention",),
                "int8/excl/ffn": ("ffn",), "int8/excl/all": ("attention", "ffn", "deltanet")}
REQUIRED_EXCLUSION_GROUPS = ("A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b", "norm",
                             "embed_tokens", "lm_head", "bias")
TOKENS_PER_PROMPT = 64
REL_TOL = 1e-12


def same(expected, observed, tol):
    """protocol_t1.same と同じ比較規則（数値は絶対許容差、その他は完全一致）。"""
    if isinstance(expected, bool) or isinstance(observed, bool):
        return expected is observed
    if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        return math.isfinite(observed) and abs(expected - observed) <= tol
    if isinstance(expected, list) and isinstance(observed, list):
        return len(expected) == len(observed) and all(
            same(e, o, tol) for e, o in zip(expected, observed))
    return expected == observed


def close(a, b):
    return (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b)))


def nonfinite_paths(obj, path="$"):
    if isinstance(obj, float) and not math.isfinite(obj):
        yield path
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from nonfinite_paths(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from nonfinite_paths(v, f"{path}[{i}]")


def sha256_json(obj):
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


class Validator:
    def __init__(self):
        self.errors = []

    def err(self, test_id, message):
        self.errors.append(f"{test_id}: {message}")

    def expect(self, cond, test_id, message):
        if not cond:
            self.err(test_id, message)
        return cond

    # ------------------------------------------------------------ スキーマ
    def schema(self, rec):
        tid = rec.get("test_id", "<missing test_id>")
        for key in FIELDS:
            if key not in rec:
                self.err(tid, f"missing field {key}")
        reasons = rec.get("null_reasons")
        if not isinstance(reasons, dict):
            self.err(tid, "missing null_reasons object")
            reasons = {}
        for key in FIELDS:
            if key in rec and rec[key] is None:
                reason = reasons.get(key)
                self.expect(isinstance(reason, str) and reason.strip(), tid,
                            f"null field {key} has no reason")
        self.expect(rec.get("verdict") in VERDICTS, tid, f"invalid verdict {rec.get('verdict')!r}")
        self.expect(isinstance(rec.get("measurements"), dict), tid, "measurements is not an object")
        for path in nonfinite_paths(rec):
            self.err(tid, f"non-finite number at {path}")

    # ------------------------------------------------------------ (a) チェック
    def check(self, rec, fmt, name):
        tid = rec["test_id"]
        m = rec["measurements"]
        assertions = m.get("assertions")
        if not self.expect(isinstance(assertions, list) and assertions, tid, "no assertions"):
            return
        failing = []
        for a in assertions:
            for key in ("name", "expected", "observed", "tolerance", "ok"):
                self.expect(key in a, tid, f"assertion missing {key}")
            if "expected" not in a or "observed" not in a:
                continue
            ok = same(a["expected"], a["observed"], a.get("tolerance", 0.0))
            self.expect(ok == a.get("ok"), tid,
                        f"assertion {a.get('name')} ok={a.get('ok')} but recomputed {ok}")
            if not ok:
                failing.append(a)
        want = "pass" if not failing else "fail"
        self.expect(rec["verdict"] == want, tid, f"verdict {rec['verdict']} but assertions say {want}")
        if failing:
            self.expect(m.get("failure_evidence") == failing, tid,
                        "failure_evidence does not list the failing assertions")
        self.expect(m.get("format") == fmt, tid, "format mismatch")
        rows = m.get("input_rows")
        if self.expect(isinstance(rows, list) and len(rows) >= 2, tid, "missing input_rows"):
            shape = [len(rows), len(rows[0])]
            self.expect(m.get("input_shape") == shape and shape[0] != shape[1], tid,
                        "input must be a recorded non-square matrix")
            self.expect(any(all(v == 0 for v in r) for r in rows), tid, "input has no zero row")
            self.expect(any(max(r, key=abs) < 0 for r in rows if any(r)), tid,
                        "input has no negative endpoint row")
        names = {a.get("name") for a in assertions}
        required = {
            "scale": {"scale_dtype", "scale_values", "zero_row_scale"},
            "direction": {"codes_values", "sign_mismatches"},
            "axis": {"scale_count_equals_out_features"},
            "broadcast": {"restored_values"},
            "max": {"format_max_code", "row_max_abs_code", "clipped_elements"},
            "double-scale": {"scale_multiplications_in_dequant", "apply_twice_weight_unchanged"},
            "precision": {"quotient_w_over_scale_fp32", "dequant_multiply_dtype"},
            "rounding": {"precision_row_codes", "integer_round_before_cast"},
            "save-load": {"codes_bitwise_equal", "scales_equal", "dtypes",
                          "restored_from_loaded_equal"},
        }[name]
        self.expect(required <= names, tid, f"missing assertions {sorted(required - names)}")
        for a in assertions:
            if a.get("name") == "format_max_code":
                self.expect(a.get("expected") == MAX_CODE[fmt], tid, "wrong expected max code")
            if a.get("name") == "zero_row_scale":
                self.expect(a.get("expected") == 1.0, tid, "zero row scale must be 1")
            if a.get("name") == "integer_round_before_cast":
                self.expect(a.get("expected") is (fmt == "int8"), tid,
                            "integer rounding expectation is wrong for the format")
        if fmt == "fp8-e5m2":
            self.expect(m.get("candidate_supported") is False, tid,
                        "E5M2 must be recorded as unsupported by the candidate")
            self.expect(isinstance(m.get("candidate_unsupported_error"), str)
                        and "Unknown quantization scheme" in m["candidate_unsupported_error"],
                        tid, "missing candidate E5M2 error evidence")
        else:
            self.expect(m.get("candidate_supported") is True and "candidate_quant" in m.get("path", ""),
                        tid, "INT8/E4M3FN must observe the candidate path")
        if name == "save-load":
            self.expect("serialization" in m, tid, "save-load must describe the serialization")

    # ------------------------------------------------------------ (b) 監査
    def audit(self, rec):
        tid = rec["test_id"]
        m = rec["measurements"]
        tensors = m.get("tensors", [])
        names = [t.get("name") for t in tensors]
        self.expect(len(tensors) == 186 and len(set(names)) == 186, tid,
                    f"expected 186 unique tensors, got {len(tensors)} ({len(set(names))} unique)")
        self.expect(m.get("expected_count") == 186 and m.get("applied_count") == 186, tid,
                    "expected/applied counts must be 186")
        self.expect(m.get("unique_measured") == len(set(names)), tid, "unique_measured mismatch")
        diff = m.get("target_diff", {})
        self.expect(isinstance(diff, dict) and set(diff) >= {
            "applied_minus_expected", "expected_minus_applied",
            "changed_minus_applied", "applied_minus_changed"}, tid, "missing target_diff")
        recomputed = set()
        for t in tensors:
            n = t.get("name")
            for key in ("shape", "cosine", "mean_abs_error", "max_abs_error", "code_zero_rate",
                        "saturation_rate", "clipped_count", "original_nan", "original_inf",
                        "restored_nan", "restored_inf", "zero_rows", "zero_rows_restored_nonzero",
                        "rows_exceeding_error_bound"):
                self.expect(key in t, tid, f"{n} missing {key}")
            if t.get("rel_l2") is None:
                self.expect(t.get("zero_norm_status") is not None, tid,
                            f"{n} rel_l2 null without zero_norm_status")
            for key in ("code_zero_rate", "saturation_rate"):
                v = t.get(key)
                self.expect(isinstance(v, (int, float)) and 0 <= v <= 1, tid, f"{n} bad {key}")
            if (t.get("original_nan") or t.get("original_inf") or t.get("restored_nan")
                    or t.get("restored_inf") or t.get("zero_rows_restored_nonzero")
                    or t.get("rows_exceeding_error_bound")
                    or t.get("rel_l2") is None or t.get("rel_l2", 0) > 0.05):
                recomputed.add(n)
        for key, lst in diff.items():
            recomputed.update(lst)
        listed = {a.get("name") for a in m.get("anomalies", [])}
        self.expect(listed == recomputed, tid, "anomaly list does not match tensor records")
        want = "pass" if not recomputed and m.get("second_call_unchanged") is True else "fail"
        self.expect(rec["verdict"] == want, tid, f"verdict {rec['verdict']} but records say {want}")
        layers = [a.get("layer") for a in m.get("anomalies", []) if a.get("layer") is not None]
        self.expect(rec.get("first_anomalous_layer") == (min(layers) if layers else None), tid,
                    "first_anomalous_layer inconsistent with anomalies")

    # ------------------------------------------------------------ (c) 品質
    def quality(self, recs, holdout_sha):
        control = recs.get("control/bf16")
        if not control:
            return
        cm = control["measurements"]
        ref = cm.get("reference", {})
        ref_ids = ref.get("reference_ids")
        ref_hash = cm.get("reference_ids_sha256")
        prompts = json.loads(HOLDOUT.read_text(encoding="utf-8"))["prompts"]
        n_tokens = TOKENS_PER_PROMPT * len(prompts)
        if self.expect(isinstance(ref_ids, list) and len(ref_ids) == len(prompts)
                       and all(len(r) == TOKENS_PER_PROMPT for r in ref_ids),
                       "control/bf16", "reference ids must cover every holdout prompt with 64 tokens"):
            self.expect(sha256_json(ref_ids) == ref_hash == ref.get("reference_ids_sha256"),
                        "control/bf16", "reference hash does not match stored reference ids")
        self.expect(ref.get("prompt_ids") == [p["id"] for p in prompts], "control/bf16",
                    "reference prompts differ from holdout")
        shift = cm.get("shift_check", {})
        self.expect(shift.get("aligned_ce", math.inf) < min(
            shift.get("logits_one_position_earlier_ce", -math.inf),
            shift.get("logits_one_position_later_ce", -math.inf)), "control/bf16",
            "coordinate check: aligned CE must be lower than shifted CE")
        ctrl_ce = cm.get("ce")
        for tid, rec in recs.items():
            m = rec["measurements"]
            for key in ("ce", "control_ce", "nll_sum", "token_count", "reference_ids_sha256",
                        "input_ids_sha256", "applied_names", "environment", "per_prompt"):
                self.expect(key in m, tid, f"measurements missing {key}")
            if not all(k in m for k in ("ce", "nll_sum", "token_count", "per_prompt")):
                continue
            self.expect(m["token_count"] == n_tokens, tid, f"token_count must be {n_tokens}")
            per = m["per_prompt"]
            self.expect(len(per) == len(prompts) and all(
                p["scored_tokens"] == TOKENS_PER_PROMPT
                and p["first_scored_position"] == p["input_length"] - 1
                and p["last_scored_position"] == p["input_length"] + TOKENS_PER_PROMPT - 2
                for p in per), tid, "scored positions must be P-1..P+62 for every prompt")
            self.expect(ref.get("input_lengths") == [p["input_length"] for p in per], tid,
                        "input lengths differ from the reference")
            self.expect(close(sum(p["nll_sum"] for p in per), m["nll_sum"]), tid,
                        "nll_sum is not the sum over prompts")
            self.expect(close(m["ce"], m["nll_sum"] / m["token_count"]), tid, "CE != NLL sum / count")
            self.expect(close(m["control_ce"], ctrl_ce), tid, "control CE differs from control/bf16")
            self.expect(m.get("reference_ids_sha256") == ref_hash, tid, "reference hash differs")
            self.expect(m.get("input_ids_sha256") == cm.get("input_ids_sha256"), tid,
                        "input hash differs")
            self.expect(m.get("holdout_file_sha256") == holdout_sha, tid,
                        "holdout file hash differs from the current prompts_holdout.json")
            ce_inc = m["ce"] - ctrl_ce
            ratio = math.exp(ce_inc)
            self.expect(close(rec["ce_increase"], ce_inc), tid, "ce_increase mismatch")
            self.expect(close(rec["degradation_ratio"], ratio), tid, "degradation_ratio mismatch")
            self.expect(close(rec["teacher_forced_ppl"], math.exp(m["ce"])), tid, "PPL != exp(CE)")
            env = m.get("environment", {})
            self.expect(env.get("model_revision") and env.get("model_id") == "Qwen/Qwen3.5-0.8B",
                        tid, "environment lacks model id/revision")
            integrity = True
            ex = m.get("exclusion_check", {})
            self.expect(isinstance(ex, dict) and ex.get("unchanged_parameters_identical") is True,
                        tid, "parameters outside the applied set changed")
            if tid.startswith("control/"):
                self.expect(not m["applied_names"], tid, "control must not apply quantization")
            else:
                integrity = m.get("expected_names_match") is True
            want = "pass" if ratio <= 1.03 and integrity else "fail"
            if tid != "control/bf16-repeat":
                self.expect(rec["verdict"] == want, tid, f"verdict {rec['verdict']} but numbers say {want}")
        rep = recs.get("control/bf16-repeat")
        if rep:
            rm = rep["measurements"]
            self.expect(rm.get("ce") == ctrl_ce and rm.get("nll_sum") == cm.get("nll_sum")
                        and rep.get("ce_increase") == 0 and rep.get("degradation_ratio") == 1
                        and rep.get("verdict") == "pass", "control/bf16-repeat",
                        "BF16 rerun does not reproduce the control exactly")
        # 除外条件: 適用集合・除外値・和集合
        applied = {}
        for tid in [t for t in recs if t.startswith(("int8/excl/", "int8-fixed/excl/"))]:
            rec = recs[tid]
            m = rec["measurements"]
            classes = EXCL_CLASSES.get(tid.replace("int8-fixed/", "int8/"))
            if not classes:
                continue
            names = m.get("applied_names", [])
            applied[tid] = set(names)
            self.expect(len(names) == len(set(names)), tid, "duplicate applied names")
            self.expect(all(any(CLASS_PATTERNS[c].match(n) for c in classes) for n in names),
                        tid, "applied name outside the class definition")
            self.expect(m.get("expected_names_match") is True and m.get("applied_count") == len(names)
                        == m.get("expected_count"), tid, "applied set differs from expected set")
            groups = m.get("exclusion_check", {}).get("groups", {})
            for g in REQUIRED_EXCLUSION_GROUPS:
                info = groups.get(g)
                self.expect(isinstance(info, dict) and info.get("identical") == info.get("count")
                            and all(d == "torch.bfloat16" for d in info.get("dtypes", [])),
                            tid, f"exclusion {g} not verified identical in BF16")
            excl = " ".join(rec.get("exclusions", []))
            for word in ("A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b", "norm",
                         "embed_tokens", "lm_head", "bias"):
                self.expect(word in excl, tid, f"exclusions list lacks {word}")
        for prefix in ("int8/", "int8-fixed/"):
            parts = [applied.get(f"{prefix}excl/{c}") for c in ("deltanet", "attention")]
            total = applied.get(f"{prefix}excl/all")
            if total is None or any(p is None for p in parts):
                continue
            ffn = {n for n in total if CLASS_PATTERNS["ffn"].match(n)}
            self.expect(total == parts[0] | parts[1] | ffn and len(ffn) == 72
                        and len(parts[0]) == 54 and len(parts[1]) == 24, f"{prefix}excl/all",
                        "all must be the union of the deltanet, attention and FFN sets")


def validate_t1(v=None, quiet=False):
    own = v is None
    v = v or Validator()
    if not PROTOCOL.exists():
        print(f"{PROTOCOL} does not exist", file=sys.stderr)
        return 1
    data = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        print("QUANT_PROTOCOL.json must be an array", file=sys.stderr)
        return 1
    holdout_sha = hashlib.sha256(HOLDOUT.read_bytes()).hexdigest()
    t1 = [r for r in data if isinstance(r, dict) and r.get("task") == "T1"]
    ids = [r.get("test_id") for r in data if isinstance(r, dict)]
    for tid in {i for i in ids if ids.count(i) > 1}:
        v.err(tid, "duplicate test_id")
    by_id = {r.get("test_id"): r for r in t1}
    for r in t1:
        v.schema(r)
    for tid in T1_REQUIRED:
        rec = by_id.get(tid)
        if not v.expect(rec is not None, tid, "required T1 test is missing"):
            continue
        v.expect(rec.get("verdict") in ("pass", "fail"), tid,
                 f"required test not measured (verdict {rec.get('verdict')})")
    quality = {}
    for tid, rec in by_id.items():
        if not isinstance(rec.get("measurements"), dict):
            continue
        kind = rec["measurements"].get("kind")
        parts = tid.split("/")
        if kind == "check" and len(parts) == 3 and parts[0] in ("check", "check-fixed") \
                and parts[1] in FORMATS and parts[2] in CHECKS:
            v.check(rec, parts[1], parts[2])
        elif kind == "full_audit":
            v.audit(rec)
        elif kind == "quality":
            quality[tid] = rec
        else:
            v.err(tid, f"unknown T1 record kind {kind!r}")
    v.quality(quality, holdout_sha)
    if not own:
        return data
    if v.errors:
        for e in v.errors:
            print(f"FAIL {e}")
        print(f"T1 validation failed: {len(v.errors)} problem(s)")
        return 1
    counts = {}
    for r in t1:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print(f"T1 validation passed: {len(t1)} records, verdicts {counts}")
    return 0


# ================================================================ T2
T1_MERGE_COMMIT = "3eee50b1728ce48634cd6ad2586a557fac46f601"
LENGTHS = (1, 16, 64, 128, 256, 512, 1024, 2048)
FP8_CLASSES = {"ffn": ("ffn",), "attention": ("attention",), "deltanet": ("deltanet",),
               "all": ("attention", "ffn", "deltanet")}
CLASS_COUNTS = {"ffn": 72, "attention": 24, "deltanet": 54, "all": 150}
RECURRENCE_FORCED = (
    "beta_sigmoid_output", "softplus_output", "A_exp_output", "decay_g", "recurrence_beta_input",
    "recurrence_g_input", "recurrence_internal_state", "recurrence_output",
    "recurrent_state_cached", "gate_norm_input", "gate_norm_scaled", "gate_silu_output",
    "gate_product",
)
EXCL_TIE_ORDER = ("all", "attention", "deltanet")
HYPOTHESIS_STATUS = {"supported", "refuted", "undetermined"}


def resolve(rec, path):
    """'measurements.reinput[1].x' 形式のパスで記録の値を取り出す。"""
    cur = rec
    for part in path.split("."):
        m = re.fullmatch(r"([^\[]+)((?:\[\d+\])*)", part)
        if not m:
            raise KeyError(path)
        cur = cur[m.group(1)]
        for idx in re.findall(r"\[(\d+)\]", m.group(2)):
            cur = cur[int(idx)]
    return cur


def t1_merge_records():
    out = subprocess.run(
        ["git", "show", f"{T1_MERGE_COMMIT}:task/qwen_quant/QUANT_PROTOCOL.json"],
        cwd=TASK_DIR, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        return None, out.stderr.strip()
    return json.loads(out.stdout), None


class T2Validator:
    def __init__(self, v, data):
        self.v = v
        self.t1 = {r["test_id"]: r for r in data if r.get("task") == "T1"}
        self.t2 = {r["test_id"]: r for r in data if r.get("task") == "T2"}
        self.holdout_sha = hashlib.sha256(HOLDOUT.read_bytes()).hexdigest()
        cm = self.t1["control/bf16"]["measurements"]
        self.ref_hash = cm["reference_ids_sha256"]
        self.in_hash = cm["input_ids_sha256"]
        self.ctrl_ce = cm["ce"]
        self.n_prompts = len(cm["reference"]["reference_ids"])

    def err(self, tid, msg):
        self.v.err(tid, msg)

    def expect(self, cond, tid, msg):
        return self.v.expect(cond, tid, msg)

    # ------------------------------------------------------------ 選定
    def best(self):
        ces = {c: self.t1[f"int8/excl/{c}"]["measurements"]["ce"] for c in EXCL_TIE_ORDER}
        low = min(ces.values())
        return next(c for c in EXCL_TIE_ORDER if ces[c] == low)

    def worst(self):
        cands = {t: r["ce_increase"] for t, r in self.t1.items()
                 if r["measurements"].get("kind") == "quality" and not t.startswith("control/")}
        return max(cands, key=lambda k: cands[k])

    def library_target(self):
        fails = {t: r["ce_increase"] for t, r in self.t1.items()
                 if r["measurements"].get("kind") == "quality" and not t.startswith("control/")
                 and r["verdict"] == "fail"}
        return max(fails, key=lambda k: fails[k]) if fails else "int8/excl/all"

    def required(self):
        ids = [f"fp8/excl/{c}" for c in FP8_CLASSES]
        ids += [f"recurrence/{p}/{q}" for p in ("bf16", "fp32") for q in ("unquantized", "int8")]
        ids += [f"length/int8/{L}" for L in LENGTHS]
        ids += ["layers/int8/best", "library/torchao/int8", "library/bitsandbytes/int8",
                "synthesis/hypotheses"]
        if self.worst() != f"int8/excl/{self.best()}":
            ids.append("layers/int8/worst")
        return ids

    # ------------------------------------------------------------ 共通
    def gate(self, tid, rec, ce, control_ce):
        inc = ce - control_ce
        self.expect(close(rec.get("ce_increase"), inc), tid, "ce_increase != CE - control CE")
        self.expect(close(rec.get("degradation_ratio"), math.exp(inc)), tid,
                    "degradation_ratio != exp(CE increase)")
        self.expect(close(rec.get("teacher_forced_ppl"), math.exp(ce)), tid, "PPL != exp(CE)")
        return math.exp(inc) <= 1.03

    def speed(self, tid, rec):
        sp, mem = rec.get("speed"), rec.get("memory")
        if not self.expect(isinstance(sp, dict) and isinstance(mem, dict), tid,
                           "speed/memory must be measured"):
            return
        tps = sp.get("tokens_per_s_runs", [])
        wall = sp.get("wall_s", [])
        ok = len(tps) == 3 and len(wall) == 3 and all(w > 0 for w in wall)
        if self.expect(ok, tid, "speed needs 3 timed runs"):
            self.expect(all(close(t, sp["scored_tokens"] / w) for t, w in zip(tps, wall)), tid,
                        "tokens/s != scored tokens / wall time")
            self.expect(close(sp.get("median_scored_tokens_per_s"), sorted(tps)[1]), tid,
                        "median tokens/s mismatch")
        self.expect("synchronize" in sp.get("method", "") and "warm-up" in sp.get("method", ""),
                    tid, "speed method must record CUDA sync and warm-up")
        self.expect(isinstance(mem.get("peak_allocated_mib"), (int, float))
                    and mem["peak_allocated_mib"] > 0, tid, "missing GPU peak allocated MiB")

    def quality(self, tid, rec, control_ce, n_tokens=None):
        m = rec["measurements"]
        n_tokens = n_tokens or TOKENS_PER_PROMPT * self.n_prompts
        for key in ("ce", "control_ce", "nll_sum", "token_count", "per_prompt",
                    "reference_ids_sha256", "holdout_file_sha256", "environment"):
            if not self.expect(key in m, tid, f"measurements missing {key}"):
                return False
        self.expect(m["token_count"] == n_tokens, tid, f"token_count must be {n_tokens}")
        self.expect(close(m["ce"], m["nll_sum"] / m["token_count"]), tid, "CE != NLL sum / count")
        self.expect(close(m["control_ce"], control_ce), tid, "control CE mismatch")
        self.expect(m["reference_ids_sha256"] == self.ref_hash, tid, "reference hash differs from T1")
        self.expect(m["holdout_file_sha256"] == self.holdout_sha, tid, "holdout hash differs")
        self.expect(len(m["per_prompt"]) == self.n_prompts and all(
            p["scored_tokens"] == TOKENS_PER_PROMPT for p in m["per_prompt"]), tid,
            "every prompt must score 64 tokens")
        env = m["environment"]
        self.expect(env.get("model_id") == "Qwen/Qwen3.5-0.8B" and env.get("model_revision"), tid,
                    "environment lacks model id/revision")
        return self.gate(tid, rec, m["ce"], control_ce)

    def applied(self, tid, rec, classes, count):
        m = rec["measurements"]
        names = m.get("applied_names", [])
        self.expect(len(names) == len(set(names)) == count == m.get("applied_count"), tid,
                    f"applied set must have {count} unique names")
        self.expect(all(any(CLASS_PATTERNS[c].match(n) for c in classes) for n in names), tid,
                    "applied name outside the class definition")
        self.expect(m.get("expected_names_match") is True, tid, "applied set differs from expected")
        ex = m.get("exclusion_check", {})
        self.expect(ex.get("unchanged_parameters_identical") is True, tid,
                    "parameters outside the applied set changed")
        groups = ex.get("groups")
        if groups is not None:
            for g in REQUIRED_EXCLUSION_GROUPS:
                info = groups.get(g)
                self.expect(isinstance(info, dict) and info.get("identical") == info.get("count"),
                            tid, f"exclusion {g} not verified identical")
        excl = " ".join(rec.get("exclusions") or [])
        for word in ("A_log", "dt_bias", "conv1d", "in_proj_a", "in_proj_b", "norm",
                     "embed_tokens", "lm_head", "bias"):
            self.expect(word in excl, tid, f"exclusions list lacks {word}")
        return set(names)

    # ------------------------------------------------------------ (d)
    def fp8(self):
        sets = {}
        for c, classes in FP8_CLASSES.items():
            tid = f"fp8/excl/{c}"
            rec = self.t2.get(tid)
            if rec is None:
                continue
            m = rec["measurements"]
            ok = self.quality(tid, rec, self.ctrl_ce)
            self.expect(m.get("input_ids_sha256") == self.in_hash, tid, "input hash differs from T1")
            sets[c] = self.applied(tid, rec, classes, CLASS_COUNTS[c])
            self.expect(m.get("dequantized_then_bf16_compute") is True and "BF16" in (
                rec.get("compute_precision") or "") and "dequantized" in rec["compute_precision"],
                tid, "must record dequantize-then-BF16 compute")
            self.expect("E4M3FN" in rec.get("scheme", "") and "448" in rec.get("scaling_method", ""),
                        tid, "scheme must be FP8 E4M3FN with max 448")
            self.expect(m.get("control_rerun", {}).get("t2_control_equals_t1") is True, tid,
                        "T2 BF16 control rerun must reproduce T1")
            self.expect(rec["verdict"] == ("pass" if ok else "fail"), tid, "verdict inconsistent")
            self.speed(tid, rec)
        if len(sets) == 4:
            self.expect(sets["all"] == sets["ffn"] | sets["attention"] | sets["deltanet"],
                        "fp8/excl/all", "all must be the union of the class sets")

    # ------------------------------------------------------------ (e)
    def recurrence(self):
        recs = {(p, q): self.t2.get(f"recurrence/{p}/{q}")
                for p in ("bf16", "fp32") for q in ("unquantized", "int8")}
        if not all(recs.values()):
            return
        ce = {k: r["measurements"]["ce"] for k, r in recs.items()}
        ctrl = ce[("bf16", "unquantized")]
        t1_deltanet = set(self.t1["int8/excl/deltanet"]["measurements"]["applied_names"])
        want = {
            "precision_diff_unquantized": ce[("fp32", "unquantized")] - ce[("bf16", "unquantized")],
            "precision_diff_int8": ce[("fp32", "int8")] - ce[("bf16", "int8")],
            "quant_diff_bf16": ce[("bf16", "int8")] - ce[("bf16", "unquantized")],
            "quant_diff_fp32": ce[("fp32", "int8")] - ce[("fp32", "unquantized")],
        }
        want["interaction_quant_diff_fp32_minus_bf16"] = (
            want["quant_diff_fp32"] - want["quant_diff_bf16"])
        for (p, q), rec in recs.items():
            tid = f"recurrence/{p}/{q}"
            m = rec["measurements"]
            ok = self.quality(tid, rec, ctrl)
            self.expect(m.get("control_test_id") == "T2:recurrence/bf16/unquantized", tid,
                        "control must be the same-path BF16 unquantized run")
            self.expect(m.get("input_ids_sha256") == self.in_hash, tid, "input hash differs from T1")
            self.expect(m.get("precision_mode") == p and m.get("quantization") == q, tid,
                        "mode labels mismatch")
            if q == "int8":
                names = self.applied(tid, rec, ("deltanet",), 54)
                self.expect(names == t1_deltanet, tid, "INT8 set differs from T1 int8/excl/deltanet")
            else:
                self.expect(not m.get("applied_names"), tid, "unquantized must apply nothing")
            obs = m.get("observed_dtypes", {})
            self.expect(set(obs) >= set(RECURRENCE_FORCED) | {"l2norm_qk_output", "out_proj_input",
                                                             "softplus_input", "beta_sigmoid_input"},
                        tid, "observed dtypes incomplete")
            if p == "fp32":
                bad = [k for k in RECURRENCE_FORCED if obs.get(k) != "torch.float32"]
                self.expect(not bad, tid, f"FP32 mode left points not in FP32: {bad}")
                self.expect(obs.get("l2norm_qk_output") == "torch.bfloat16"
                            and obs.get("out_proj_input") == "torch.bfloat16", tid,
                            "FP32 mode must not convert the whole model (l2norm/out_proj stay BF16)")
            else:
                self.expect(obs.get("beta_sigmoid_output") == "torch.bfloat16", tid,
                            "BF16 control must observe the native BF16 beta sigmoid")
            chunk = m.get("chunk_rule_internal_op_dtypes", {})
            self.expect(chunk.get("exp") == ["torch.float32"] and chunk.get("cumsum") ==
                        ["torch.float32"], tid, "chunk rule internal exp/cumsum dtype not observed")
            be = m.get("backend", {})
            self.expect(be.get("chunk_rule") and "fla_available" in be, tid, "backend not recorded")
            bd = m.get("backend_difference", {})
            self.expect("logits_bitwise_equal" in bd and close(
                bd.get("ce_alternate_minus_native", math.nan),
                bd.get("alternate_bf16_ce", math.nan) - bd.get("native_ce", math.nan)), tid,
                "alternate vs native backend difference missing or inconsistent")
            self.expect(close(bd.get("alternate_bf16_ce"), ctrl), tid,
                        "alternate BF16 CE differs from recurrence/bf16/unquantized")
            c = m.get("contrasts", {})
            for k, val in want.items():
                self.expect(close(c.get(k), val), tid, f"contrast {k} inconsistent with CEs")
            pc_ = m.get("pair_comparison", {})
            pair = ce[(p, "unquantized")]
            self.expect(close(pc_.get("pair_control_ce"), pair)
                        and close(pc_.get("pair_ce_increase"), m["ce"] - pair)
                        and close(pc_.get("pair_degradation_ratio"), math.exp(m["ce"] - pair)),
                        tid, "pair comparison inconsistent")
            self.expect(rec["verdict"] == ("pass" if ok else "fail"), tid, "verdict inconsistent")
            self.speed(tid, rec)

    # ------------------------------------------------------------ (f)
    def lengths(self):
        best = self.best()
        for L in LENGTHS:
            tid = f"length/int8/{L}"
            rec = self.t2.get(tid)
            if rec is None:
                continue
            m = rec["measurements"]
            self.expect(m.get("selected_condition") == f"int8/excl/{best}", tid,
                        f"selected condition must be int8/excl/{best}")
            self.expect(m.get("context_length") == L, tid, "context_length mismatch")
            per = m.get("per_prompt", [])
            self.expect(len(per) == self.n_prompts and all(
                p["tokens_before_first_scored_token"] == L and p["first_scored_position"] == L - 1
                and p["last_scored_position"] == L + TOKENS_PER_PROMPT - 2
                and p["scored_tokens"] == TOKENS_PER_PROMPT
                and p["input_sha256_bf16"] == p["input_sha256_int8"] for p in per), tid,
                "per-prompt context length/positions/inputs inconsistent")
            self.expect(m.get("inputs_identical_bf16_int8") is True, tid, "BF16/INT8 inputs differ")
            self.expect(m.get("reference_ids_sha256") == self.ref_hash, tid, "reference hash differs")
            n = TOKENS_PER_PROMPT * self.n_prompts
            self.expect(m.get("token_count") == n, tid, f"token_count must be {n}")
            self.expect(close(sum(p["int8_nll_sum"] for p in per), m.get("nll_sum"))
                        and close(sum(p["bf16_nll_sum"] for p in per), m.get("bf16_nll_sum")), tid,
                        "NLL sums are not the sum over prompts")
            self.expect(close(m["ce"], m["nll_sum"] / n)
                        and close(m["control_ce"], m["bf16_nll_sum"] / n), tid, "CE arithmetic")
            ok = self.gate(tid, rec, m["ce"], m["control_ce"])
            cos = m.get("logit_cosine_by_scored_position", [])
            self.expect(len(cos) == TOKENS_PER_PROMPT and all(-1 <= c <= 1 + 1e-12 for c in cos)
                        and close(m.get("mean_logit_cosine"), sum(cos) / len(cos)), tid,
                        "per-position cosine missing or inconsistent with the mean")
            fc = [p["first_prediction_cosine"] for p in per]
            fd = [p["first_prediction_ce_diff"] for p in per]
            self.expect(close(m.get("first_prediction_cosine_mean"), sum(fc) / len(fc))
                        and close(m.get("first_prediction_ce_diff_mean"), sum(fd) / len(fd)), tid,
                        "first-prediction metrics inconsistent")
            self.expect(len(m.get("layer_output_rel_l2_scored_positions", [])) == 24, tid,
                        "per-layer error by length missing")
            self.applied(tid, rec, FP8_CLASSES[best], CLASS_COUNTS[best])
            self.expect(rec["verdict"] == ("pass" if ok else "fail"), tid, "verdict inconsistent")

    # ------------------------------------------------------------ (g)
    def layers(self):
        best, worst = self.best(), self.worst()
        want = {"layers/int8/best": f"int8/excl/{best}"}
        if worst != f"int8/excl/{best}":
            want["layers/int8/worst"] = worst
        else:
            self.expect("layers/int8/worst" not in self.t2, "layers/int8/worst",
                        "worst equals best, so worst must not be recorded")
        for tid, cond in want.items():
            rec = self.t2.get(tid)
            if rec is None:
                continue
            m = rec["measurements"]
            self.expect(m.get("condition") == cond, tid, f"condition must be {cond}")
            layers = m.get("layers", [])
            noise = m.get("bf16_rerun_rel_l2", [])
            if not self.expect(len(layers) == 24 and len(noise) == 24, tid,
                               "need 24 decoder layers and BF16 rerun noise"):
                continue
            for i, x in enumerate(layers):
                self.expect(x.get("layer") == i and x.get("layer_type") in (
                    "linear_attention", "full_attention") and isinstance(x.get("rel_l2"), float)
                    and isinstance(x.get("mean_position_cosine"), float)
                    and {"p50", "p90", "p99", "max", "position_0_mean"} <= set(
                        x.get("position_rel_l2", {})), tid, f"layer {i} record incomplete")
            rels = [x["rel_l2"] for x in layers]
            jump, prev = None, 0.0
            for i, r in enumerate(rels):
                if r > noise[i] and r >= 0.01 and r >= 2.0 * prev:
                    jump = i
                    break
                prev = r
            self.expect(m.get("first_jump_layer") == jump, tid, f"first jump must be {jump}")
            incs = [rels[i] - (rels[i - 1] if i else 0.0) for i in range(24)]
            max_inc = max(range(24), key=lambda i: incs[i])
            self.expect(m.get("max_increase_layer") == max_inc, tid, "max increase layer mismatch")
            target = jump if jump is not None else max_inc
            self.expect(m.get("probed_layer") == target, tid, "probed layer mismatch")
            ri = {x.get("layer"): x for x in m.get("reinput", [])}
            probe = {i for i in (target - 1, target, target + 1) if 0 <= i < 24}
            self.expect(set(ri) == probe, tid, "re-input must cover the target and its neighbours")
            for i, x in ri.items():
                self.expect(close(x.get("normal_input_rel_l2"), rels[i])
                            and isinstance(x.get("reference_reinput_rel_l2"), float), tid,
                            f"re-input layer {i} must list normal and re-input errors")
            t = ri.get(target, {})
            supported = (jump is not None and t.get("reference_reinput_rel_l2", 0) > noise[target]
                         and t.get("reference_reinput_rel_l2", 0) >= 0.5 * rels[target])
            self.expect(m.get("jump_supported_by_reinput") is supported, tid, "support flag mismatch")
            self.expect(rec.get("first_anomalous_layer") == (target if supported else None), tid,
                        "first_anomalous_layer must be the supported layer or null")
            self.expect(m.get("expected_names_match") is True, tid, "applied set mismatch")

    # ------------------------------------------------------------ (h)
    def library(self):
        target = self.library_target()
        tid = "library/torchao/int8"
        rec = self.t2.get(tid)
        if rec is not None:
            m = rec["measurements"]
            self.expect(rec["verdict"] in ("pass", "fail"), tid, "torchao must be measured")
            self.expect(m.get("target_condition") == target, tid, f"target must be {target}")
            ok = self.quality(tid, rec, self.ctrl_ce)
            names = set(m.get("applied_names", []))
            t1_names = set(self.t1[target]["measurements"]["applied_names"])
            uncompared = set(m.get("uncompared_scope", []))
            self.expect(names == t1_names - uncompared and m.get("same_applied_set_as_t1") is
                        (not uncompared), tid, "torchao applied set differs from the T1 set")
            self.expect(m.get("exclusion_check", {}).get("unchanged_parameters_identical") is True,
                        tid, "parameters outside the torchao set changed")
            ih = m.get("inhouse_same_scope", {})
            self.expect(isinstance(ih.get("ce"), float) and close(
                ih.get("ce_increase"), ih["ce"] - self.ctrl_ce), tid, "in-house same-scope CE missing")
            if not uncompared:
                self.expect(ih.get("equals_t1") is True and ih.get("ce") == self.t1[target][
                    "measurements"]["ce"], tid, "in-house re-measurement must reproduce T1")
            self.speed(tid, rec)
            self.speed(tid + " (in-house)", ih)
            self.speed(tid + " (control)", m.get("control_same_scope", {}))
            meth = m.get("method", {})
            self.expect(meth.get("torchao_scale_dtype") and meth.get("torchao_code_range_observed")
                        and meth.get("linear_dispatch_ops_sample", {}).get("ops"), tid,
                        "torchao method observations missing")
            self.expect(m.get("library_info", {}).get("version"), tid, "torchao version missing")
            want = "pass" if ok and names == t1_names - uncompared else "fail"
            self.expect(rec["verdict"] == want, tid, "verdict inconsistent")
        tid = "library/bitsandbytes/int8"
        rec = self.t2.get(tid)
        if rec is not None:
            m = rec["measurements"]
            if rec["verdict"] == "blocked":
                load = m.get("load", {})
                self.expect(load.get("import") == "failed" and load.get("exception")
                            and load.get("exception_type") and load.get("python"), tid,
                            "blocked bitsandbytes needs the exception and environment")
                self.expect(isinstance(m.get("environment"), dict), tid, "environment missing")
            else:
                self.quality(tid, rec, self.ctrl_ce)
                self.speed(tid, rec)
                self.expect(m.get("activation_precision") and m.get("outlier_path"), tid,
                            "bitsandbytes activation precision/outlier path not recorded")

    # ------------------------------------------------------------ 仮説
    def synthesis(self):
        tid = "synthesis/hypotheses"
        rec = self.t2.get(tid)
        if rec is None:
            return
        hyps = rec["measurements"].get("hypotheses", [])
        self.expect(len(hyps) >= 5, tid, "too few hypotheses")
        for h in hyps:
            hid = h.get("id")
            self.expect(h.get("status") in HYPOTHESIS_STATUS and h.get("rule"), tid,
                        f"{hid}: invalid status or missing rule")
            if h.get("status") != "undetermined":
                self.expect(h.get("evidence"), tid, f"{hid}: decided without evidence")
            for e in h.get("evidence", []):
                src = e.get("source", "")
                task, _, test_id = src.partition(":")
                pool = self.t1 if task == "T1" else self.t2 if task == "T2" else {}
                target = pool.get(test_id)
                if not self.expect(target is not None, tid, f"{hid}: unknown evidence {src}"):
                    continue
                try:
                    val = resolve(target, e.get("path", ""))
                except (KeyError, IndexError, TypeError):
                    self.err(tid, f"{hid}: path {e.get('path')} not found in {src}")
                    continue
                self.expect(val == e.get("value"), tid,
                            f"{hid}: evidence {src} {e.get('path')} does not match the record")

    def run(self):
        for tid in self.required():
            rec = self.t2.get(tid)
            if self.expect(rec is not None, tid, "required T2 test is missing"):
                self.v.schema(rec)
                if tid not in ("library/bitsandbytes/int8", "synthesis/hypotheses"):
                    self.expect(rec.get("verdict") in ("pass", "fail"), tid,
                                f"required test not measured (verdict {rec.get('verdict')})")
        self.fp8()
        self.recurrence()
        self.lengths()
        self.layers()
        self.library()
        self.synthesis()


def validate_final():
    v = Validator()
    if not PROTOCOL.exists():
        print(f"{PROTOCOL} does not exist", file=sys.stderr)
        return 1
    data = validate_t1(v)
    if not isinstance(data, list):
        return 1
    old, error = t1_merge_records()
    if old is None:
        v.err("T1-preservation", f"cannot read QUANT_PROTOCOL.json at {T1_MERGE_COMMIT}: {error}")
    else:
        old_t1 = [r for r in old if r.get("task") == "T1"]
        cur_t1 = [r for r in data if isinstance(r, dict) and r.get("task") == "T1"]
        v.expect(len(old_t1) == len(old) and cur_t1 == old_t1, "T1-preservation",
                 f"T1 records differ from the T1 merge commit ({len(cur_t1)} now, {len(old_t1)} then)")
        v.expect(data[:len(old)] == old, "T1-preservation",
                 "T1 records must stay first and unchanged; T2 records are appended")
    others = {r.get("task") for r in data if isinstance(r, dict)} - {"T1", "T2"}
    v.expect(not others, "tasks", f"unexpected task labels {sorted(others)}")
    try:
        T2Validator(v, data).run()
    except (KeyError, TypeError, ValueError) as e:
        v.err("T2", f"validator could not read records: {type(e).__name__}: {e}")
    if v.errors:
        for e in v.errors:
            print(f"FAIL {e}")
        print(f"final validation failed: {len(v.errors)} problem(s)")
        return 1
    counts = {}
    for r in data:
        key = (r["task"], r["verdict"])
        counts[key] = counts.get(key, 0) + 1
    summary = ", ".join(f"{t}/{vd}={n}" for (t, vd), n in sorted(counts.items()))
    print(f"final validation passed: {len(data)} records ({summary}); "
          f"T1 records identical to {T1_MERGE_COMMIT[:7]}")
    return 0


COMMANDS = {"t1": validate_t1, "final": validate_final}


def main(argv):
    if len(argv) != 2 or argv[1] not in COMMANDS:
        print(f"usage: protocol_validate.py {{{','.join(COMMANDS)}}}", file=sys.stderr)
        return 2
    return COMMANDS[argv[1]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
