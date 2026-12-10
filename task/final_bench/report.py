#!/usr/bin/env python3
"""最終ベンチの集計（build）と検証（check）。

使い方:
    python -B task/final_bench/report.py build --root task/final_bench
    python -B task/final_bench/report.py check --root task/final_bench

build: raw/session.json・raw/{hf,backbone,final}.json・同名 .log / .smi.log から FINAL_BENCH.json と
       FINAL_BENCH.md を生成する。重大な問題（同日・同一GPUでない、失敗ログの欠落など）があれば
       成果物は書いたうえで非ゼロで終了する（問題は JSON の checks.problems に残る）。
check: 成果物を読み取り専用で検査し、入力から再計算した結果と相違があれば非ゼロで終了する。

入力（session.json）の契約:
    {"session_id", "started_at", "finished_at",
     "hardware": {"gpu_name", "gpu_uuid", "gpu_memory_total_mib", "driver_version", "cuda_version",
                  "unavailable_reasons": {<key>: <理由>}},   # 取得不能項目は値 null + 理由
     "engines": {"hf"|"backbone"|"final": {"started_at", "finished_at", "returncode", "status", "reason",
                  "context_reasons": {"512": <理由>, ...}, "json", "log", "smi_log", "pid"?}}}
    相対パスは --root 基準（見つからなければリポジトリルート基準）で解決する。

値は丸めずに JSON へ保存し、表（Markdown）でのみ丸める。
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
from pathlib import Path

BASELINE_DIR = Path(__file__).resolve().parents[1] / "baseline"
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))
import common as C  # noqa: E402

ENGINES = ("hf", "backbone", "final")
CONTEXTS = tuple(C.CONTEXT_LENGTHS)  # (512, 4096, 32768)
NEW_TOKENS = C.MAX_NEW_TOKENS
TRIAL_KEYS = ("ttft_ms", "total_ms", "prefill_tok_s", "decode_tok_s", "prompt_tokens", "generated_tokens")
PATH_HF = "hf_transformers"
PATH_STATIC = "static_graph"
PATH_EAGER_OVERFLOW = "eager_overflow"
PATH_EAGER_CONTEXT_LIMIT = "eager_context_limit"
EAGER_PATHS = (PATH_EAGER_OVERFLOW, PATH_EAGER_CONTEXT_LIMIT)
KNOWN_PATHS = (PATH_HF, PATH_STATIC) + EAGER_PATHS
VLLM_REF = "task/baseline/vllm/reference/results.json"
VLLM_REF_DATE = "2026-12-04"
SCHEMA = "final_bench_report/v1"
JSON_NAME = "FINAL_BENCH.json"
MD_NAME = "FINAL_BENCH.md"
REL_TOL = 1e-9
HW_KEYS = ("gpu_name", "gpu_uuid", "gpu_memory_total_mib", "driver_version", "cuda_version")
ENGINE_LABEL = {"hf": "HF transformers", "backbone": "土台 (backbone)", "final": "最終 (final)"}
DEFAULT_CODE = {"hf": "task/baseline/bench_hf.py"}


# ---------------------------------------------------------------------------------------------
# 小道具
# ---------------------------------------------------------------------------------------------

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_finite_num(x) -> bool:
    return is_num(x) and math.isfinite(x)


def close(a, b) -> bool:
    return is_finite_num(a) and is_finite_num(b) and math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12)


def sanitize(obj):
    """厳密 JSON に載らない非有限値を文字列へ置き換える（証跡として残すため）。"""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return f"non-finite:{obj!r}"
    return obj


def find_nonfinite(obj, path="") -> list[str]:
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += find_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += find_nonfinite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        out.append(path or "<root>")
    return out


def date_of(ts) -> str | None:
    if isinstance(ts, str) and re.match(r"^\d{4}-\d{2}-\d{2}", ts):
        return ts[:10]
    return None


class Layout:
    """--root（task/final_bench）とリポジトリルートの対応。出力の参照パスはリポジトリルート相対。"""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.repo = self.root.parents[1]
        self.raw = self.root / "raw"

    def rel(self, p: Path) -> str:
        p = Path(p).resolve()
        try:
            return p.relative_to(self.repo).as_posix()
        except ValueError:
            return p.as_posix()

    def resolve(self, given, default: str) -> Path:
        if isinstance(given, str) and given:
            g = Path(given)
            if g.is_absolute():
                return g
            for base in (self.root, self.repo):
                if (base / g).exists():
                    return (base / g).resolve()
            return (self.root / g).resolve()
        return (self.root / default).resolve()

    def raw_log_ok(self, p: Path) -> bool:
        p = Path(p).resolve()
        try:
            p.relative_to(self.raw)
        except ValueError:
            return False
        return p.is_file() and p.stat().st_size > 0


def load_json(path: Path):
    """(doc, error)。NaN 等は読み込み、後段で非有限値として扱う。"""
    if not path.is_file():
        return None, f"missing file {path.name}"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except Exception as e:  # noqa: BLE001
        return None, f"unparseable {path.name}: {type(e).__name__}: {e}"


# ---------------------------------------------------------------------------------------------
# 要約・比較
# ---------------------------------------------------------------------------------------------

def derived(n: int, ttft_ms: float, total_ms: float) -> tuple[float, float]:
    """(prefill_tok_s, decode_tok_s)。decode = 127 / ((total−ttft)/1000)、prefill = 入力長 / (ttft/1000)。"""
    return n / (ttft_ms / 1000.0), (NEW_TOKENS - 1) / ((total_ms - ttft_ms) / 1000.0)


def summarize_trials(trials: list[dict]) -> dict:
    """全 5 試行から common.summarize（inclusive 四分位）で要約する。外れ値も除外しない。"""
    ttft = [t["ttft_ms"] for t in trials]
    pre, dec = zip(*(derived(t["prompt_tokens"], t["ttft_ms"], t["total_ms"]) for t in trials))
    s_ttft, s_dec, s_pre = C.summarize(ttft), C.summarize(list(dec)), C.summarize(list(pre))
    pick = lambda s: {k: s[k] for k in ("median", "iqr", "q1", "q3", "min", "max", "samples")}  # noqa: E731
    return {
        "method": "common.summarize (statistics.quantiles n=4 method=inclusive) over all trials",
        "ttft_ms": pick(s_ttft),
        "decode_tok_s": pick(s_dec),
        "prefill_tok_s": pick(s_pre),
    }


def output_identity(trials: list[dict]) -> dict:
    groups: list[list[int]] = []
    reps: list = []
    for i, t in enumerate(trials):
        ids = t.get("output_ids")
        for g, r in zip(groups, reps):
            if r == ids:
                g.append(i)
                break
        else:
            groups.append([i])
            reps.append(ids)
    return {"identical_across_trials": len(groups) == 1 and bool(trials),
            "distinct_outputs": len(groups), "trial_groups": groups}


def hf_compare(cell: dict, hf_cell: dict | None, engine: str) -> dict:
    """同一文脈・同一試行番号の 128 個の ID を位置ごとに比較する。"""
    if cell["status"] != "ok":
        return {"status": "not_applicable", "rate": None, "reason": "cell is not a valid measurement"}
    if hf_cell is None or hf_cell["status"] != "ok":
        why = "no HF cell" if hf_cell is None else f"HF cell is not valid: {hf_cell.get('reason')}"
        return {"status": "no_reference", "rate": None,
                "reason": f"no valid HF reference for this context ({why})"}
    if cell["prompt_ids"] != hf_cell["prompt_ids"]:
        return {"status": "incomparable", "rate": None,
                "reason": "input token ids differ from the HF cell of the same context"}
    per, tot = [], 0
    for i, (a, b) in enumerate(zip(cell["trials"], hf_cell["trials"])):
        m = sum(1 for x, y in zip(a["output_ids"], b["output_ids"]) if x == y)
        first = next((j for j, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"])) if x != y), None)
        per.append({"trial": i, "matches": m, "rate": m / NEW_TOKENS, "first_mismatch_position": first})
        tot += m
    out = {"status": "ok", "rate": tot / (NEW_TOKENS * len(per)), "matches": tot,
           "compared_tokens": NEW_TOKENS * len(per), "per_trial": per,
           "method": "position-wise equality of the 128 output ids, same context and same trial index"}
    if engine == "hf":
        out["note"] = "HF itself (reference)"
    return out


# ---------------------------------------------------------------------------------------------
# セルの検証
# ---------------------------------------------------------------------------------------------

def validate_ok_cell(cell: dict, n: int, engine: str, child: dict) -> list[str]:
    """status=ok の子セルが契約を満たすかを調べ、違反理由を返す（空なら有効）。"""
    errs = []
    bad = find_nonfinite(cell)
    if bad:
        errs.append(f"non-finite values at {bad[:5]}")
    if cell.get("prompt_tokens") != n:
        errs.append(f"prompt_tokens={cell.get('prompt_tokens')!r} != {n}")
    pid = cell.get("prompt_ids")
    if not (isinstance(pid, list) and len(pid) == n and all(isinstance(x, int) and not isinstance(x, bool) for x in pid)):
        errs.append(f"prompt_ids must be {n} integers")
    if cell.get("warmups") != C.WARMUP:
        errs.append(f"warmups={cell.get('warmups')!r} != {C.WARMUP}")
    trials = cell.get("trials")
    if not isinstance(trials, list) or len(trials) != C.TRIALS:
        errs.append(f"trials must have exactly {C.TRIALS} entries")
        trials = trials if isinstance(trials, list) else []
    for i, t in enumerate(trials):
        if not isinstance(t, dict):
            errs.append(f"trial {i} is not an object")
            continue
        miss = [k for k in TRIAL_KEYS + ("path", "output_ids") if k not in t]
        if miss:
            errs.append(f"trial {i} lacks {miss}")
            continue
        if "trial" in t and t["trial"] != i:
            errs.append(f"trial {i} carries trial index {t['trial']!r} (order broken)")
        oid = t["output_ids"]
        if not (isinstance(oid, list) and len(oid) == NEW_TOKENS
                and all(isinstance(x, int) and not isinstance(x, bool) for x in oid)):
            errs.append(f"trial {i} output_ids must be {NEW_TOKENS} integers")
        if t["prompt_tokens"] != n or t["generated_tokens"] != NEW_TOKENS:
            errs.append(f"trial {i} prompt/generated tokens {t['prompt_tokens']!r}/{t['generated_tokens']!r}")
        a, b = t["ttft_ms"], t["total_ms"]
        if not (is_finite_num(a) and is_finite_num(b) and 0 < a < b):
            errs.append(f"trial {i} needs finite 0 < ttft_ms < total_ms (got {a!r}, {b!r})")
            continue
        pre, dec = derived(n, a, b)
        if not close(t["prefill_tok_s"], pre) or not close(t["decode_tok_s"], dec):
            errs.append(f"trial {i} prefill/decode tok/s inconsistent with ttft_ms/total_ms")
        if t["path"] not in KNOWN_PATHS:
            errs.append(f"trial {i} unknown path {t['path']!r}")
    va, vr = cell.get("vram_peak_allocated_mib"), cell.get("vram_peak_reserved_mib")
    if not (is_finite_num(va) and is_finite_num(vr) and 0 < va <= vr):
        errs.append(f"VRAM peaks must be finite with 0 < allocated <= reserved (got {va!r}, {vr!r})")
    if not isinstance(cell.get("gpu_poll_summary"), dict):
        errs.append("gpu_poll_summary missing")
    if errs:
        return errs
    errs += path_errors(engine, n, [t["path"] for t in trials], child)
    if "paths" in cell and sorted(cell["paths"]) != sorted({t["path"] for t in trials}):
        errs.append(f"cell paths {cell['paths']!r} disagree with trial paths")
    return errs


def expected_paths(engine: str, n: int, child: dict) -> tuple[str, ...]:
    if engine == "hf":
        return (PATH_HF,)
    limit = (child.get("config") or {}).get("static_context_limit")
    if not isinstance(limit, int):
        return (PATH_STATIC,) + EAGER_PATHS
    if n + NEW_TOKENS > limit:
        return (PATH_EAGER_CONTEXT_LIMIT,)
    return (PATH_STATIC, PATH_EAGER_OVERFLOW)


def path_errors(engine: str, n: int, paths: list[str], child: dict) -> list[str]:
    exp = expected_paths(engine, n, child)
    errs = []
    if len(set(paths)) != 1:
        errs.append(f"trials ran on mixed paths {sorted(set(paths))}")
    wrong = sorted({p for p in paths if p not in exp})
    if wrong:
        errs.append(f"path {wrong} is not valid for {engine}@{n} (expected one of {list(exp)})")
    return errs


def path_label(engine: str, n: int, path: str | None) -> str:
    if path is None:
        return ""
    if path in EAGER_PATHS:
        return f"eagerフォールバック時の実測 ({path})"
    return path


def smi_visibility(summary) -> dict:
    if not isinstance(summary, dict):
        return {"status": "unknown", "note": "gpu_poll_summary missing"}
    polls = summary.get("polls") or 0
    unavail = summary.get("polls_unavailable") or 0
    own = summary.get("polls_listing_own_pid") or 0
    others = summary.get("polls_with_other_compute_apps") or 0
    if polls == 0 or unavail >= polls:
        status, note = "unavailable", "nvidia-smi compute-apps query unavailable; interference not observable"
    elif unavail:
        status, note = "partial", f"{unavail}/{polls} nvidia-smi polls unavailable"
    elif own == 0:
        status, note = "own_pid_not_listed", ("nvidia-smi did not list the measuring PID (e.g. WSL); "
                                              "other processes may be invisible")
    else:
        status, note = "visible", "nvidia-smi listed the measuring PID"
    return {"status": status, "note": note, "polls": polls, "polls_unavailable": unavail,
            "polls_listing_own_pid": own, "polls_with_other_compute_apps": others}


# ---------------------------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------------------------

def hw_value(hw: dict, key: str):
    v = hw.get(key)
    if isinstance(v, dict) and ("value" in v or "reason" in v):
        return v.get("value"), v.get("reason")
    reason = (hw.get("unavailable_reasons") or {}).get(key) or hw.get(f"{key}_reason")
    return v, reason


def parse_driver(csv_text) -> str | None:
    if not isinstance(csv_text, str):
        return None
    lines = [l.strip() for l in csv_text.splitlines() if l.strip()]
    if len(lines) < 2:
        return None
    head = [h.strip() for h in lines[0].split(",")]
    row = [c.strip() for c in lines[1].split(",")]
    for h, c in zip(head, row):
        if h.startswith("driver_version"):
            return c
    return None


def preflight_versions(session_engine: dict | None) -> dict:
    """session.json の engines[対象].environment（対象別プリフライト）から版数を取り出す。"""
    envd = (session_engine or {}).get("environment")
    if not isinstance(envd, dict):
        return {}
    pf = envd.get("preflight") if isinstance(envd.get("preflight"), dict) else {}
    pv = pf.get("package_versions") if isinstance(pf.get("package_versions"), dict) else {}
    pk = pf.get("packages") if isinstance(pf.get("packages"), dict) else {}
    out = {"python": envd.get("python") or pf.get("python"),
           "torch": envd.get("torch") or pf.get("torch") or pv.get("torch") or pk.get("torch"),
           "torch_cuda": pf.get("torch_cuda"),
           "transformers": envd.get("transformers") or pf.get("transformers") or pv.get("transformers")
           or pk.get("transformers"),
           "triton": pv.get("triton") or pk.get("triton"),
           "executable": pf.get("executable") or envd.get("interpreter")}
    return {k: v for k, v in out.items() if v is not None}


def engine_env(child: dict | None, child_err: str | None, session_engine: dict | None = None) -> dict:
    """子 JSON が記録した実行環境を優先し、欠けた版数を対象別プリフライトから補う。"""
    env = (child or {}).get("env") or {}
    pre = preflight_versions(session_engine)
    out = {}
    src = {"python": env.get("python"), "torch": env.get("torch"), "torch_cuda": env.get("torch_cuda"),
           "transformers": env.get("transformers"), "triton": env.get("triton"), "gpu": env.get("gpu"),
           "driver": parse_driver(env.get("nvidia_smi_driver"))}
    for k, v in src.items():
        if v is not None:
            out[k] = {"value": v}
        elif pre.get(k) is not None:
            out[k] = {"value": pre[k], "source": "session.json engines.environment (preflight)"}
        else:
            why = child_err or f"not recorded in raw child env ({k})"
            pre_why = (((session_engine or {}).get("environment") or {}).get("unavailable_reasons") or {}).get(k) \
                if isinstance((session_engine or {}).get("environment"), dict) else None
            out[k] = {"value": None, "reason": why + (f"; preflight: {pre_why}" if pre_why else "")}
    out["platform"] = env.get("platform")
    out["executable"] = env.get("executable") or pre.get("executable")
    envd = (session_engine or {}).get("environment")
    if isinstance(envd, dict):
        out["interpreter"] = envd.get("interpreter")
        out["preflight_ok"] = envd.get("ok", not envd.get("problems"))
        out["preflight_problems"] = envd.get("problems") or []
    return out


def session_engines(session: dict) -> tuple[dict, list[str]]:
    eng = session.get("engines")
    problems = []
    if isinstance(eng, list):
        names = [e.get("engine") for e in eng if isinstance(e, dict)]
        dup = sorted({x for x in names if names.count(x) > 1 and x is not None})
        if dup:
            problems.append(f"session.json lists engines more than once: {dup}")
        eng = {e.get("engine"): e for e in eng if isinstance(e, dict)}
    if not isinstance(eng, dict):
        eng = {}
        problems.append("session.json has no engines map")
    return eng, problems


def failure_cell(engine: str, n: int, reason: str, log_rel: str | None, source: str, *,
                 partial: dict | None = None, evidence: dict | None = None) -> dict:
    cell = {"engine": engine, "context": n, "status": "failed", "reason": reason, "source": source,
            "log": log_rel, "path": None, "path_label": "", "trials": [], "summary": None,
            "vram_peak_allocated_mib": None, "vram_peak_reserved_mib": None}
    if partial is not None:
        cell["partial"] = sanitize(partial)
        tr = partial.get("trials")
        cell["trials"] = sanitize(tr) if isinstance(tr, list) else []
    if evidence is not None:
        cell["evidence"] = sanitize(evidence)
    return cell


def build_doc(root) -> dict:
    L = Layout(root)
    problems: list[str] = []
    inputs: dict[str, str | None] = {}

    def note_input(p: Path):
        inputs[L.rel(p)] = sha256_bytes(p.read_bytes()) if p.is_file() else None

    sess_path = L.raw / "session.json"
    note_input(sess_path)
    session, serr = load_json(sess_path)
    if session is None or not isinstance(session, dict):
        problems.append(f"session.json unusable: {serr or 'not an object'}")
        session = {}
    eng_map, p = session_engines(session)
    problems += p

    hw = session.get("hardware") if isinstance(session.get("hardware"), dict) else {}
    hardware = {}
    for k in HW_KEYS:
        v, why = hw_value(hw, k)
        if v is None and not why:
            why = "not reported in session.json"
            problems.append(f"hardware.{k} missing without a reason")
        hardware[k] = {"value": v} if v is not None else {"value": None, "reason": why}

    # 対象ごとの読み込み
    children, child_errs, logs, smi_logs, engines_out = {}, {}, {}, {}, []
    for e in ENGINES:
        se = eng_map.get(e) if isinstance(eng_map.get(e), dict) else {}
        jp = L.resolve(se.get("json"), f"raw/{e}.json")
        lp = L.resolve(se.get("log"), f"raw/{e}.log")
        sp = L.resolve(se.get("smi_log"), f"raw/{e}.smi.log")
        for x in (jp, lp, sp):
            note_input(x)
        child, cerr = load_json(jp)
        if child is not None and not isinstance(child, dict):
            child, cerr = None, f"{jp.name} is not an object"
        if child is not None and child.get("engine") != e:
            problems.append(f"{jp.name} holds engine={child.get('engine')!r}, not {e!r}")
            child, cerr = None, f"{jp.name} holds a different engine"
        children[e], child_errs[e] = child, cerr
        logs[e] = lp if L.raw_log_ok(lp) else None
        smi_logs[e] = sp if L.raw_log_ok(sp) else None
        cfg = (child or {}).get("config") or {}
        code_path = cfg.get("module_path") or DEFAULT_CODE.get(e)
        engines_out.append({
            "engine": e,
            "label": ENGINE_LABEL[e],
            "code_path": code_path,
            "source_sha256": cfg.get("module_sha256") or cfg.get("bench_hf_sha256"),
            "git_commit": ((child or {}).get("env") or {}).get("git_commit"),
            "model": (child or {}).get("model"),
            "model_revision": (child or {}).get("model_revision"),
            "model_loaded_commit": (child or {}).get("model_loaded_commit"),
            "config": sanitize(cfg),
            "env": engine_env(child, cerr, se),
            "run": sanitize({k: se.get(k) for k in ("started_at", "finished_at", "returncode", "status",
                                                      "reason", "context_reasons", "pid") if k in se}),
            "child_sessions": sanitize((child or {}).get("sessions")),
            "superseded_cells_count": len((child or {}).get("superseded_cells") or []),
            "raw": {"json": L.rel(jp), "log": L.rel(lp), "smi_log": L.rel(sp),
                    "json_error": cerr, "log_nonempty": logs[e] is not None,
                    "smi_log_nonempty": smi_logs[e] is not None},
        })
        if not se:
            problems.append(f"session.json has no entry for engine {e}")

    # 条件（対象単位）
    cond_errs = {}
    for e in ENGINES:
        c = children[e]
        if c is None:
            continue
        errs = []
        if c.get("model") != C.MODEL_ID or c.get("model_revision") != C.MODEL_REVISION:
            errs.append(f"model {c.get('model')}@{c.get('model_revision')} != {C.MODEL_ID}@{C.MODEL_REVISION}")
        cfg = c.get("config") or {}
        want = {"dtype": C.DTYPE, "batch_size": C.BATCH_SIZE, "do_sample": C.DO_SAMPLE,
                "max_new_tokens": C.MAX_NEW_TOKENS, "warmup": C.WARMUP, "trials": C.TRIALS}
        for k, v in want.items():
            if cfg.get(k) != v:
                errs.append(f"config.{k}={cfg.get(k)!r} != {v!r}")
        cond_errs[e] = errs

    # 対象の重複実行（実行区間の重なり）。--resume で同じ対象の起動が複数回あると、対象単位の
    # started_at〜finished_at は他の対象の起動をまたいでしまうため、子の起動（attempt）単位で比較する。
    intervals = []
    for e in ENGINES:
        se = eng_map.get(e) or {}
        spans = [(a.get("started_at"), a.get("finished_at")) for a in se.get("attempts") or []]
        if not spans:
            spans = [(se.get("started_at"), se.get("finished_at"))]
        for s, f in spans:
            if isinstance(s, str) and isinstance(f, str):
                intervals.append((e, s, f))
    overlaps = []
    for i in range(len(intervals)):
        for j in range(i + 1, len(intervals)):
            a, b = intervals[i], intervals[j]
            if a[0] != b[0] and a[1] < b[2] and b[1] < a[2]:
                pair = sorted([a[0], b[0]], key=ENGINES.index)
                if pair not in overlaps:
                    overlaps.append(pair)
    overlapped = {x for pair in overlaps for x in pair}

    # セル
    cells = []
    for e in ENGINES:
        se = eng_map.get(e) if isinstance(eng_map.get(e), dict) else {}
        child = children[e]
        log_rel = L.rel(logs[e]) if logs[e] else None
        ctx_reasons = se.get("context_reasons") or {}
        for n in CONTEXTS:
            raw = ((child or {}).get("cells") or {}).get(str(n)) if child else None
            if not isinstance(raw, dict):
                why = ctx_reasons.get(str(n)) or se.get("reason") or (
                    f"not measured: {child_errs[e] or 'child produced no cell'} "
                    f"(status={se.get('status')!r}, returncode={se.get('returncode')!r})")
                if child is not None and not ctx_reasons.get(str(n)) and not se.get("reason"):
                    why = (f"not measured: no cell in {e}.json "
                           f"(status={se.get('status')!r}, returncode={se.get('returncode')!r})")
                cell = failure_cell(e, n, why, log_rel, "session.json")
            elif raw.get("status") != "ok":
                cell = failure_cell(e, n, str(raw.get("reason") or "failed without a reason in child JSON"),
                                    log_rel, f"{e}.json", partial=raw)
            else:
                errs = list(cond_errs.get(e, [])) + validate_ok_cell(raw, n, e, child)
                interference = None
                summ = raw.get("gpu_poll_summary")
                if isinstance(summ, dict) and (summ.get("polls_with_other_compute_apps") or 0) > 0:
                    interference = ("other compute processes detected by nvidia-smi during trials "
                                    f"({summ.get('polls_with_other_compute_apps')} polls)")
                if e in overlapped:
                    interference = (interference + "; " if interference else "") + \
                        f"engine run overlapped with {sorted(x for p in overlaps if e in p for x in p if x != e)}"
                if errs:
                    cell = failure_cell(e, n, "invalid measurement: " + "; ".join(errs), log_rel, f"{e}.json",
                                        evidence=raw)
                elif interference:
                    cell = failure_cell(e, n, "interference: " + interference, log_rel, f"{e}.json",
                                        evidence=raw)
                    cell["interference"] = interference
                else:
                    trials = [{"trial": i, **{k: t[k] for k in TRIAL_KEYS}, "path": t["path"],
                               **{k: v for k, v in t.items() if k not in TRIAL_KEYS + ("path", "output_ids", "trial")},
                               "output_ids": t["output_ids"]} for i, t in enumerate(raw["trials"])]
                    path = trials[0]["path"]
                    cell = {"engine": e, "context": n, "status": "ok", "reason": None, "source": f"{e}.json",
                            "log": log_rel, "path": path, "path_label": path_label(e, n, path),
                            "prompt_tokens": n, "prompt_ids": raw["prompt_ids"], "warmups": raw["warmups"],
                            "warmup_records": raw.get("warmup_records"),
                            "trials": trials, "summary": summarize_trials(trials),
                            "aggregate_recomputed": C.aggregate(trials),
                            "vram_peak_allocated_mib": raw["vram_peak_allocated_mib"],
                            "vram_peak_reserved_mib": raw["vram_peak_reserved_mib"],
                            "gpu_poll_summary": raw["gpu_poll_summary"],
                            "output_ids_capture": raw.get("output_ids_capture")}
            cell["smi_visibility"] = smi_visibility(
                raw.get("gpu_poll_summary") if isinstance(raw, dict) else None)
            cell["smi_log"] = L.rel(smi_logs[e]) if smi_logs[e] else None
            cell["output_identity"] = output_identity(cell["trials"]) if cell["status"] == "ok" else None
            if cell["status"] != "ok":
                if not log_rel:
                    problems.append(f"{e}@{n} failed but raw log {e}.log under raw/ is missing or empty")
                if not cell.get("reason"):
                    problems.append(f"{e}@{n} failed without a reason")
            cells.append(cell)

    by = {(c["engine"], c["context"]): c for c in cells}
    for c in cells:
        c["hf_match"] = hf_compare(c, by.get(("hf", c["context"])), c["engine"])

    # 同日・同一 GPU
    dates = {}
    for k in ("started_at", "finished_at"):
        dates[f"session.{k}"] = date_of(session.get(k))
    for e in ENGINES:
        se = eng_map.get(e) or {}
        for k in ("started_at", "finished_at"):
            if se.get(k) is not None:
                dates[f"{e}.{k}"] = date_of(se.get(k))
        for i, s in enumerate((children[e] or {}).get("sessions") or []):
            for k in ("started_at", "finished_at"):
                if isinstance(s, dict) and s.get(k) is not None:
                    dates[f"{e}.child_session[{i}].{k}"] = date_of(s.get(k))
    distinct_dates = sorted({d for d in dates.values() if d})
    if any(v is None for k, v in dates.items() if k.startswith("session.")):
        problems.append("session started_at/finished_at missing or not ISO dates")
    if len(distinct_dates) != 1:
        problems.append(f"measurements are not on the same day: {distinct_dates}")
    gpu_names = {e: (children[e] or {}).get("env", {}).get("gpu") for e in ENGINES}
    drivers = {e: parse_driver((children[e] or {}).get("env", {}).get("nvidia_smi_driver")) for e in ENGINES}
    hw_name, hw_driver = hardware["gpu_name"]["value"], hardware["driver_version"]["value"]
    for e in ENGINES:
        if gpu_names[e] and hw_name and gpu_names[e] != hw_name:
            problems.append(f"{e} ran on GPU {gpu_names[e]!r} != session GPU {hw_name!r}")
        if drivers[e] and hw_driver and drivers[e] != hw_driver:
            problems.append(f"{e} driver {drivers[e]!r} != session driver {hw_driver!r}")
    seen = {v for v in gpu_names.values() if v}
    if len(seen) > 1:
        problems.append(f"engines ran on different GPUs: {sorted(seen)}")
    if overlaps:
        problems.append(f"engine runs overlapped in time: {overlaps}")

    # vLLM 参考記録
    vp = L.repo / VLLM_REF
    vref = {"path": VLLM_REF, "date": VLLM_REF_DATE, "rerun": False}
    if vp.is_file():
        vbytes = vp.read_bytes()
        vref["sha256"] = sha256_bytes(vbytes)
        try:
            vd = json.loads(vbytes)
            vref["engine"] = vd.get("engine")
            vref["reference_values"] = {
                str(n): {k: (vd.get("results", {}).get(str(n), {}).get(k) or {}).get("median")
                         for k in ("ttft_ms", "decode_tok_s", "prefill_tok_s")}
                for n in CONTEXTS}
            if vd.get("engine") != "vllm":
                problems.append(f"{VLLM_REF} is not a vLLM result")
        except Exception as ex:  # noqa: BLE001
            problems.append(f"{VLLM_REF} unparseable: {ex}")
        if VLLM_REF_DATE.encode() not in vbytes:
            problems.append(f"{VLLM_REF} does not carry date {VLLM_REF_DATE}")
    else:
        vref["sha256"] = None
        problems.append(f"vLLM reference {VLLM_REF} is missing")

    vnote = (f"vLLM は再実行していない。{VLLM_REF_DATE} の {VLLM_REF} を参考記録として引用する"
             "（同日・同一セッションの計測ではない）。")
    notes = [
        vnote,
        "値は丸めずに保存する（表でのみ丸める）。要約は common.summarize（inclusive 四分位）で全 5 試行から求める。",
        "decode tok/s = 127 / ((total_ms − ttft_ms) / 1000)、prefill tok/s = 入力長 / (ttft_ms / 1000)。",
        "VRAM は torch.cuda.max_memory_allocated / max_memory_reserved の計測区間ピーク（MiB）。",
        "HF 一致率は同一文脈・同一試行番号の 128 個の出力 ID を位置ごとに比較した値。HF 自身は 1.0。",
        "32768 で eager 経路のセルは「eagerフォールバック時の実測」。",
        "干渉（他 compute プロセス検出・対象の重複実行）のあるセルは失敗扱いとし、数値は evidence に残す。",
        "未測定・失敗セルの数値は 0 で埋めず null とする。",
    ]
    doc = {
        "schema": SCHEMA,
        "session": {"session_id": session.get("session_id"), "started_at": session.get("started_at"),
                    "finished_at": session.get("finished_at"),
                    "date": distinct_dates[0] if len(distinct_dates) == 1 else None,
                    "hardware": hardware},
        "conditions": {
            "model": C.MODEL_ID, "model_revision": C.MODEL_REVISION, "dtype": C.DTYPE,
            "batch_size": C.BATCH_SIZE, "do_sample": C.DO_SAMPLE, "greedy": True,
            "max_new_tokens": NEW_TOKENS, "ignore_eos": True, "warmup": C.WARMUP, "trials": C.TRIALS,
            "contexts": list(CONTEXTS), "engine_order": list(ENGINES),
            "prompt": "task/baseline/common.py build_prompt + task/baseline/prompts.json",
            "quartiles": "statistics.quantiles(n=4, method='inclusive')",
            "decode_tok_s": "127 / ((total_ms - ttft_ms) / 1000)",
            "prefill_tok_s": "prompt_tokens / (ttft_ms / 1000)",
        },
        "engines": engines_out,
        "cells": cells,
        "checks": {
            "dates": dates, "distinct_dates": distinct_dates,
            "engine_gpus": gpu_names, "engine_drivers": drivers,
            "engine_overlaps": overlaps,
            "problems": problems,
        },
        "vllm_reference": vref,
        "inputs": inputs,
        "notes": notes,
    }
    doc = sanitize(doc)
    doc["status"] = artifact_status(doc, root)
    return doc


def artifact_status(doc: dict, root) -> str:
    """成果物 JSON の status と Markdown の「状態」を同じ判定から生成する。9 セルがすべて有効で、
    HF 一致率がすべて記録され、既存の検証（validate_artifact）で問題がないときだけ complete。"""
    cells = doc.get("cells") or []
    ok = (len(cells) == len(ENGINES) * len(CONTEXTS)
          and all(c.get("status") == "ok" for c in cells)
          and all((c.get("hf_match") or {}).get("rate") is not None for c in cells)
          and not validate_artifact(doc, root, check_status=False))
    return "complete" if ok else "incomplete"


# ---------------------------------------------------------------------------------------------
# 表
# ---------------------------------------------------------------------------------------------

def fmt(x, nd):
    return "—" if x is None else f"{x:,.{nd}f}"


def md_escape(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def render_md(doc: dict) -> str:
    s = doc["session"]
    hw = s["hardware"]
    hwv = lambda k: hw[k]["value"] if hw[k]["value"] is not None else f"取得不能（{hw[k].get('reason')}）"  # noqa: E731
    lines = [
        "# FINAL_BENCH: HF・土台・最終の比較（同日・同一GPU）",
        "",
        f"セッション `{s['session_id']}`／{s['started_at']} 〜 {s['finished_at']}／"
        f"GPU {hwv('gpu_name')}（{hwv('gpu_uuid')}, {hwv('gpu_memory_total_mib')} MiB）／"
        f"ドライバ {hwv('driver_version')}／CUDA（nvidia-smi）{hwv('cuda_version')}",
        "",
        f"状態 `{doc.get('status')}`",
        "",
        "| 対象 | 入力トークン | 経路／未測定理由 | TTFT 中央値 ms／IQR | decode 中央値 tok/s／IQR | "
        "prefill 中央値 tok/s | VRAM allocated／reserved MiB | HF 一致率 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for c in doc["cells"]:
        label = ENGINE_LABEL[c["engine"]]
        if c["status"] == "ok":
            sm = c["summary"]
            route = md_escape(c["path_label"])
            ttft = f"{fmt(sm['ttft_ms']['median'], 2)}／{fmt(sm['ttft_ms']['iqr'], 2)}"
            dec = f"{fmt(sm['decode_tok_s']['median'], 1)}／{fmt(sm['decode_tok_s']['iqr'], 1)}"
            pre = fmt(sm["prefill_tok_s"]["median"], 0)
            vram = f"{fmt(c['vram_peak_allocated_mib'], 1)}／{fmt(c['vram_peak_reserved_mib'], 1)}"
            m = c["hf_match"]
            hfm = fmt(m["rate"], 4) if m["rate"] is not None else f"—（{md_escape(m['reason'])}）"
        else:
            log = c.get("log")
            link = f"（[生ログ]({log.removeprefix('task/final_bench/')})）" if log else "（生ログなし）"
            reason = c["reason"] if len(c["reason"]) <= 240 else c["reason"][:240] + "…（全文は JSON）"
            route = f"未測定・失敗: {md_escape(reason)}{link}"
            ttft = dec = pre = vram = hfm = "—"
        lines.append(f"| {label} | {c['context']:,} | {route} | {ttft} | {dec} | {pre} | {vram} | {hfm} |")
    lines += ["", "注:"]
    lines += [f"- {n}" for n in doc["notes"]]
    lines.append(f"- 参照: vLLM 参考記録 `{doc['vllm_reference']['path']}`（{doc['vllm_reference']['date']}）、"
                 "全試行と要約値は `FINAL_BENCH.json`、原データは `raw/`。")
    vis = sorted({c["smi_visibility"]["status"] for c in doc["cells"]})
    lines.append(f"- nvidia-smi 可視性: {', '.join(vis)}（詳細は各セルの smi_visibility）。")
    if doc["checks"]["problems"]:
        lines.append("- 検証で見つかった問題: " + md_escape("; ".join(doc["checks"]["problems"])))
    return "\n".join(lines) + "\n"


def dump_json(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


# ---------------------------------------------------------------------------------------------
# check: 成果物そのものの不変条件
# ---------------------------------------------------------------------------------------------

def validate_artifact(doc: dict, root, check_status: bool = True) -> list[str]:
    L = Layout(root)
    errs = []
    if check_status:
        if doc.get("status") not in ("complete", "incomplete"):
            errs.append(f"status must be 'complete' or 'incomplete' (got {doc.get('status')!r})")
        elif doc.get("status") != artifact_status({k: v for k, v in doc.items() if k != "status"}, root):
            errs.append(f"status {doc.get('status')!r} does not recompute")
    if find_nonfinite(doc):
        errs.append("non-finite numbers in FINAL_BENCH.json")
    cells = doc.get("cells")
    if not isinstance(cells, list):
        return errs + ["cells missing"]
    keys = [(c.get("engine"), c.get("context")) for c in cells]
    if len(set(keys)) != len(keys):
        errs.append("duplicate cells")
    if keys != [(e, n) for e in ENGINES for n in CONTEXTS]:
        errs.append(f"cells must be exactly 9 in order hf, backbone, final × {list(CONTEXTS)}")
    by = {(c.get("engine"), c.get("context")): c for c in cells}
    cond = doc.get("conditions") or {}
    if (cond.get("model"), cond.get("model_revision"), cond.get("max_new_tokens"), cond.get("trials"),
            cond.get("warmup")) != (C.MODEL_ID, C.MODEL_REVISION, NEW_TOKENS, C.TRIALS, C.WARMUP):
        errs.append("conditions differ from common.py")
    for c in cells:
        tag = f"{c.get('engine')}@{c.get('context')}"
        if c.get("status") == "ok":
            n = c["context"]
            if len(c.get("prompt_ids") or []) != n or c.get("prompt_tokens") != n:
                errs.append(f"{tag}: input length != {n}")
            tr = c.get("trials") or []
            if [t.get("trial") for t in tr] != list(range(C.TRIALS)):
                errs.append(f"{tag}: trials must be 0..{C.TRIALS - 1} in order")
            for t in tr:
                if len(t.get("output_ids") or []) != NEW_TOKENS:
                    errs.append(f"{tag}: trial {t.get('trial')} output length != {NEW_TOKENS}")
                if t.get("path") != c.get("path"):
                    errs.append(f"{tag}: trial path differs from cell path")
            try:
                if c.get("summary") != summarize_trials(tr):
                    errs.append(f"{tag}: summary does not match trials")
            except Exception as ex:  # noqa: BLE001
                errs.append(f"{tag}: summary not recomputable ({ex})")
            va, vr = c.get("vram_peak_allocated_mib"), c.get("vram_peak_reserved_mib")
            if not (is_finite_num(va) and is_finite_num(vr) and 0 < va <= vr):
                errs.append(f"{tag}: VRAM allocated/reserved order")
            if c["engine"] == "hf" or n == 32768:
                eng = next((x for x in doc.get("engines", []) if x.get("engine") == c["engine"]), {})
                pe = path_errors(c["engine"], n, [t.get("path") for t in tr], {"config": eng.get("config") or {}})
                if pe:
                    errs.append(f"{tag}: {'; '.join(pe)}")
            if n == 32768 and c.get("path") in EAGER_PATHS and "eagerフォールバック時の実測" not in c.get("path_label", ""):
                errs.append(f"{tag}: eager 32768 cell must be labelled as eager fallback")
            if (c.get("gpu_poll_summary") or {}).get("polls_with_other_compute_apps"):
                errs.append(f"{tag}: interference detected but cell is ok")
            if c.get("hf_match") != hf_compare(c, by.get(("hf", n)), c["engine"]):
                errs.append(f"{tag}: HF match does not recompute")
            if c.get("output_identity") != output_identity(tr):
                errs.append(f"{tag}: output identity does not recompute")
        elif c.get("status") == "failed":
            if not c.get("reason"):
                errs.append(f"{tag}: failed cell without reason")
            log = c.get("log")
            if not log or not str(log).startswith("task/final_bench/raw/") or not L.raw_log_ok(L.repo / log):
                errs.append(f"{tag}: failed cell needs a non-empty raw log under task/final_bench/raw/ (got {log!r})")
            if c.get("summary") is not None or c.get("vram_peak_allocated_mib") is not None:
                errs.append(f"{tag}: failed cell must not carry summary numbers")
            if (c.get("hf_match") or {}).get("rate") is not None:
                errs.append(f"{tag}: failed cell must not carry an HF match rate")
        else:
            errs.append(f"{tag}: unknown status {c.get('status')!r}")
    for n in CONTEXTS:
        h = by.get(("hf", n))
        if h and h.get("status") == "ok" and (h.get("hf_match") or {}).get("rate") != 1.0:
            errs.append(f"hf@{n}: HF self match must be 1.0")
    v = doc.get("vllm_reference") or {}
    if v.get("path") != VLLM_REF or v.get("date") != VLLM_REF_DATE or not (L.repo / VLLM_REF).is_file():
        errs.append("vLLM reference source missing or wrong")
    elif v.get("sha256") != sha256_bytes((L.repo / VLLM_REF).read_bytes()):
        errs.append("vLLM reference sha256 mismatch")
    if not any(VLLM_REF in n and VLLM_REF_DATE in n for n in doc.get("notes", [])):
        errs.append("notes must cite the vLLM reference with its date and path")
    ch = doc.get("checks") or {}
    if len(ch.get("distinct_dates") or []) != 1:
        errs.append("measurements are not on a single day")
    if ch.get("engine_overlaps"):
        errs.append(f"engine runs overlapped: {ch['engine_overlaps']}")
    errs += [f"problem: {p}" for p in ch.get("problems") or []]
    return errs


def diff_paths(a, b, path="") -> list[str]:
    if type(a) is not type(b):
        return [path or "<root>"]
    if isinstance(a, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k}")
            else:
                out += diff_paths(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [f"{path}[len]"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_paths(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [path or "<root>"]


def run_check(root) -> list[str]:
    root = Path(root)
    errs = []
    jp, mp = root / JSON_NAME, root / MD_NAME
    disk, jerr = load_json(jp)
    if disk is None:
        return [f"{JSON_NAME}: {jerr}"]
    md = mp.read_text(encoding="utf-8") if mp.is_file() else None
    if md is None:
        errs.append(f"{MD_NAME} missing")
    errs += validate_artifact(disk, root)
    try:
        if md is not None and md != render_md(disk):
            errs.append(f"{MD_NAME} does not match {JSON_NAME}")
    except Exception as ex:  # noqa: BLE001
        errs.append(f"{MD_NAME} not renderable from {JSON_NAME}: {ex}")
    fresh = build_doc(root)
    d = diff_paths(fresh, disk)
    if d:
        errs.append(f"{JSON_NAME} differs from recomputation from raw inputs at {d[:10]}"
                    + (f" (+{len(d) - 10} more)" if len(d) > 10 else ""))
    if md is not None and md != render_md(fresh):
        errs.append(f"{MD_NAME} differs from recomputation from raw inputs")
    return errs


def run_build(root) -> list[str]:
    root = Path(root)
    doc = build_doc(root)
    (root / JSON_NAME).write_text(dump_json(doc), encoding="utf-8")
    (root / MD_NAME).write_text(render_md(doc), encoding="utf-8")
    return validate_artifact(doc, root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, h in (("build", "raw/ から FINAL_BENCH.json と FINAL_BENCH.md を生成する"),
                    ("check", "成果物を読み取り専用で検査し、入力から再計算して突き合わせる")):
        p = sub.add_parser(name, help=h)
        p.add_argument("--root", required=True, help="task/final_bench")
    a = ap.parse_args(argv)
    errs = run_build(a.root) if a.cmd == "build" else run_check(a.root)
    for e in errs:
        print(f"[{a.cmd}] ERROR: {e}", file=sys.stderr)
    if not errs:
        print(f"[{a.cmd}] OK: {Path(a.root) / JSON_NAME}, {Path(a.root) / MD_NAME}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
