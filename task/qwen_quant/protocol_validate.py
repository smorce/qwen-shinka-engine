"""QUANT_PROTOCOL.json の検証（標準ライブラリのみ、モデルは実行しない）。

使い方: python3 -B task/qwen_quant/protocol_validate.py t1
問題があれば英語のメッセージを列挙して終了コード 1、なければ 0。
"""

import hashlib
import json
import math
import re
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


def validate_t1():
    v = Validator()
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


COMMANDS = {"t1": validate_t1}


def main(argv):
    if len(argv) != 2 or argv[1] not in COMMANDS:
        print(f"usage: protocol_validate.py {{{','.join(COMMANDS)}}}", file=sys.stderr)
        return 2
    return COMMANDS[argv[1]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv))
