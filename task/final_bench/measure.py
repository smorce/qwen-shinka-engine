#!/usr/bin/env python3
"""最終ベンチの計測アダプタ（子プロセス用 CLI）。HF・土台（backbone）・最終（final）の 3 対象を同一条件で測る。

使い方:
    python -B task/final_bench/measure.py --engine {hf,backbone,final} --output FILE --smi-log FILE \
        [--contexts 512,4096,32768]

条件は task/baseline/BASELINE.md と common.py に従う（同一モデル・固定リビジョン・BF16・バッチ 1・greedy・
新規 128 固定、入力は common.build_prompt の ID 列そのまま、EOS のロジットは保持し EOS 停止だけ無効）。
各文脈でウォームアップ 2 回 → 同期 → torch ピーク統計リセット → 計測 5 回 → 直後に allocated/reserved ピーク。
計測中は common.ComputeAppsPoller（1 秒周期）で nvidia-smi を --smi-log へ逐次記録する。

- hf: 既存の bench_hf.child をそのまま実行する。入力 ID は common.build_prompt、各試行の出力 ID は計測後に
  呼ばれる common.trial_metrics の薄いラッパーで採取する（呼び出し元フレームの gen）。HF 側の streamer・
  ウォームアップ・生成・計測・ピーク取得には介入しない。元のベンチ結果は baseline_result に格納する。
- backbone / final: 各モジュールの load_model_and_tokenizer と decode_greedy を呼ぶ。TTFT の境界だけを
  一時ラッパーで記録する（静的経路は _StaticDecoder.stage_prefill の直後、eager 経路は _decode 内の
  backbone 2 回目の forward 直前）。ラッパーは finally で必ず復元する。

確定したセルごとに出力 JSON を原子的に保存する。--contexts で未着手セルだけを後から追記実行できる。
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "task" / "baseline"
HF_BENCH_PATH = BASELINE_DIR / "bench_hf.py"
# HF 用キャッシュは子インタープリタの sys.prefix/hf-home（run_session.py の child_env と同じ）。
# ベースライン配下にリンクやキャッシュを作らない。
HF_HOME = Path(sys.prefix) / "hf-home"
ENGINE_PATHS = {
    "backbone": ROOT / "task" / "qwen_backbone" / "candidate_phase3.py",
    "final": ROOT / "task" / "qwen_deltanet" / "initial.py",
}
ENGINES = ("hf", "backbone", "final")

# common.py はトップレベルで標準ライブラリしか import しないため、どの venv からでも読める。
# bench_hf.py も同じディレクトリを sys.path に入れて `import common` するので、同一モジュールを共有する。
if str(BASELINE_DIR) not in sys.path:
    sys.path.insert(0, str(BASELINE_DIR))
import common as C  # noqa: E402

PATH_HF = "hf_transformers"
PATH_STATIC = "static_graph"
PATH_EAGER_OVERFLOW = "eager_overflow"
PATH_EAGER_CONTEXT_LIMIT = "eager_context_limit"


def log(msg: str) -> None:
    """生ログへ逐次 flush する（親プロセスが標準出力をファイルへ流す前提）。"""
    print(f"[measure {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def log_exception(prefix: str, exc: BaseException) -> None:
    log(f"{prefix}: {type(exc).__name__}: {exc}")
    traceback.print_exception(type(exc), exc, exc.__traceback__, file=sys.stdout)
    sys.stdout.flush()


def parse_contexts(text: str | None) -> list[int]:
    """--contexts を解釈する。既定は common.CONTEXT_LENGTHS の順（512, 4096, 32768）。
    指定時も既定の順序に並べ替え、未知の値・重複は拒否する。"""
    default = list(C.CONTEXT_LENGTHS)
    if text is None:
        return default
    values = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            n = int(part)
        except ValueError:
            raise ValueError(f"invalid context length: {part!r}") from None
        if n not in default:
            raise ValueError(f"context length {n} is not one of {default}")
        if n in values:
            raise ValueError(f"duplicate context length: {n}")
        values.append(n)
    if not values:
        raise ValueError("--contexts must list at least one context length")
    return [n for n in default if n in values]


def atomic_write_json(path: Path, obj) -> None:
    """同一ディレクトリの一時ファイルへ書いて fsync し、os.replace で置き換える。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_config() -> dict:
    return {
        "dtype": C.DTYPE,
        "batch_size": C.BATCH_SIZE,
        "do_sample": C.DO_SAMPLE,
        "max_new_tokens": C.MAX_NEW_TOKENS,
        "warmup": C.WARMUP,
        "trials": C.TRIALS,
        "default_context_order": list(C.CONTEXT_LENGTHS),
        "prompt": "common.build_prompt token ids used as-is (no chat template)",
        "vram_peak_scope": "measured trials only (synchronize + reset_peak_memory_stats after warmups; "
                           "max_memory_allocated/reserved right after the 5th trial)",
        "gpu_poll": "common.ComputeAppsPoller(interval_s=1.0) during the measured trials",
    }


class ResultStore:
    """子の成果物 JSON。確定セルごとに原子的に保存する。既存ファイルがあれば未着手セルの追記として扱う。"""

    def __init__(self, path: Path, engine: str, contexts: list[int]):
        self.path = Path(path)
        self.engine = engine
        doc = None
        if self.path.exists():
            doc = json.loads(self.path.read_text(encoding="utf-8"))
            if doc.get("engine") != engine:
                raise ValueError(f"{self.path} holds engine={doc.get('engine')!r}, not {engine!r}")
            for n in contexts:
                cell = doc.get("cells", {}).get(str(n))
                if cell is not None and cell.get("status") == "ok":
                    raise ValueError(f"context {n} is already measured (status=ok) in {self.path}; "
                                     "refusing to overwrite")
            # 再実行で置き換わる失敗セルは消さずに残す。
            for n in contexts:
                old = doc.get("cells", {}).pop(str(n), None)
                if old is not None:
                    doc.setdefault("superseded_cells", []).append({"context": str(n), "cell": old})
        if doc is None:
            doc = {"engine": engine, "model": C.MODEL_ID, "model_revision": C.MODEL_REVISION,
                   "config": {}, "env": {}, "cells": {}, "sessions": []}
        self.doc = doc
        self.session = {
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "pid": os.getpid(),
            "argv": list(sys.argv),
            "contexts": list(contexts),
            "status": "running",
        }
        self.doc.setdefault("sessions", []).append(self.session)

    def set_cell(self, n: int, cell: dict) -> None:
        cells = dict(self.doc.get("cells", {}))
        cells[str(n)] = cell
        self.doc["cells"] = {k: cells[k] for k in sorted(cells, key=int)}
        self.save()
        log(f"[{n}] saved cell status={cell.get('status')} -> {self.path}")

    def finish(self, status: str) -> None:
        self.session["status"] = status
        self.session["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.save()

    def save(self) -> None:
        atomic_write_json(self.path, self.doc)


# ---------------------------------------------------------------------------------------------
# HF: bench_hf.child をそのまま実行し、入力 ID・出力 ID だけを薄いラッパーで採取する
# ---------------------------------------------------------------------------------------------

class HFCapture:
    """common.build_prompt / common.trial_metrics の薄いラッパーと、確定セルの回収。

    どちらも元関数へそのまま委譲し、引数・戻り値は変えない。trial_metrics のラッパーは bench_hf.child の
    フレーム（呼び出し元）の gen を読むだけで、計測区間（generate と同期・時刻取得）の後に呼ばれる。"""

    def __init__(self, common, child_fn, store: ResultStore, contexts: list[int]):
        self.C = common
        self.child_code = child_fn.__code__
        self.store = store
        self.contexts = list(contexts)
        self.orig_build_prompt = common.build_prompt
        self.orig_trial_metrics = common.trial_metrics
        self.prompt_ids: dict[int, list[int]] = {}
        self.outputs: dict[int, list[dict]] = {}
        self.finalized: set[str] = set()
        self.problems: list[str] = []
        self.child_frame = None

    # --- ラッパー本体 -------------------------------------------------------------------------
    def build_prompt(self, tokenizer, target_tokens, prompts=None):
        frame = sys._getframe(1)
        try:
            text, ids = self.orig_build_prompt(tokenizer, target_tokens, prompts)
            if frame.f_code is self.child_code:
                self.child_frame = frame
                # 次の文脈の開始時点で、child の results に確定済みのセルを保存する。
                self.finalize_completed(frame.f_locals.get("results"))
                self.prompt_ids[target_tokens] = [int(t) for t in ids]
                self.outputs.setdefault(target_tokens, [])
                log(f"[{target_tokens}] context start (hf): prompt ids captured ({len(ids)} tokens)")
            else:
                self.problem(f"build_prompt called from unexpected caller "
                             f"{frame.f_code.co_qualname} ({frame.f_code.co_filename}); prompt ids not captured")
            return text, ids
        finally:
            del frame

    def trial_metrics(self, prompt_tokens, generated_tokens, ttft_ms, total_ms):
        frame = sys._getframe(1)
        ids, err = None, None
        try:
            if frame.f_code is not self.child_code:
                raise RuntimeError(f"unexpected caller {frame.f_code.co_qualname} "
                                   f"({frame.f_code.co_filename}), expected bench_hf.child")
            loc = frame.f_locals
            if loc.get("n") != prompt_tokens:
                raise RuntimeError(f"caller context n={loc.get('n')!r} != prompt_tokens={prompt_tokens!r}")
            gen = loc.get("gen")
            if not isinstance(gen, list):
                raise RuntimeError(f"caller gen is {type(gen).__name__}, expected list")
            if len(gen) != self.C.MAX_NEW_TOKENS or generated_tokens != len(gen):
                raise RuntimeError(f"caller gen has {len(gen)} ids (generated_tokens={generated_tokens}), "
                                   f"expected {self.C.MAX_NEW_TOKENS}")
            if not all(type(t) is int for t in gen):
                raise RuntimeError("caller gen contains non-int ids")
            ids = list(gen)
        except Exception as e:  # noqa: BLE001 — 採取の不備は計測を止めずに生ログと JSON へ明示する
            err = f"{type(e).__name__}: {e}"
        finally:
            del frame
        caps = self.outputs.setdefault(prompt_tokens, [])
        caps.append({"output_ids": ids, "error": err})
        if err is None:
            log(f"[{prompt_tokens}] trial {len(caps) - 1}: path={PATH_HF} output ids captured ({len(ids)})")
        else:
            self.problem(f"[{prompt_tokens}] trial {len(caps) - 1}: output id capture failed: {err}")
        return self.orig_trial_metrics(prompt_tokens, generated_tokens, ttft_ms, total_ms)

    def problem(self, msg: str) -> None:
        self.problems.append(msg)
        log(f"ERROR (id capture): {msg}")

    @contextlib.contextmanager
    def installed(self):
        """ラッパーと対象文脈を一時的に差し込み、finally で元に戻す。"""
        C_ = self.C
        saved = (C_.build_prompt, C_.trial_metrics, C_.CONTEXT_LENGTHS)
        try:
            C_.build_prompt = self.build_prompt
            C_.trial_metrics = self.trial_metrics
            # child は C.CONTEXT_LENGTHS を順に回すので、--contexts の対象だけに絞る（リストは新規に作る）。
            C_.CONTEXT_LENGTHS = list(self.contexts)
            yield self
        finally:
            C_.build_prompt, C_.trial_metrics, C_.CONTEXT_LENGTHS = saved

    # --- セルの確定 ---------------------------------------------------------------------------
    def _trials_with_ids(self, n: int, metrics: list[dict]) -> tuple[list[dict], list[str]]:
        caps = self.outputs.get(n, [])
        problems = []
        if len(caps) != len(metrics):
            problems.append(f"{len(caps)} id captures for {len(metrics)} trials")
        trials = []
        for i, m in enumerate(metrics):
            cap = caps[i] if i < len(caps) else {"output_ids": None, "error": "no capture for this trial"}
            t = {**m, "path": PATH_HF, "output_ids": cap["output_ids"]}
            if cap["error"] is not None:
                t["output_ids_error"] = cap["error"]
                problems.append(f"trial {i}: {cap['error']}")
            trials.append(t)
        return trials, problems

    def cell_from_result(self, n: int, r: dict) -> dict:
        if r.get("prompt_tokens") != n:
            raise RuntimeError(f"bench_hf result for {n} has prompt_tokens={r.get('prompt_tokens')}")
        metrics = r["trials"]
        trials, problems = self._trials_with_ids(n, metrics)
        prompt_ids = self.prompt_ids.get(n)
        if prompt_ids is None or len(prompt_ids) != n:
            problems.append(f"prompt ids missing or wrong length for {n}")
        for p in problems:
            self.problem(f"[{n}] {p}")
        return {
            "status": "ok",
            "prompt_tokens": n,
            "prompt_ids": prompt_ids,
            "warmups": self.C.WARMUP,
            "warmup_records": None,  # HF のウォームアップは bench_hf.child 内で実行される（数値は生ログのみ）
            "trials": trials,
            "aggregate": self.C.aggregate(metrics),
            "vram_peak_allocated_mib": r["vram_peak_allocated_mib"],
            "vram_peak_reserved_mib": r["vram_peak_reserved_mib"],
            "gpu_poll_summary": r["nvidia_smi_compute_apps_during_summary"],
            "paths": [PATH_HF],
            "output_ids_capture": {"status": "ok" if not problems else "incomplete", "problems": problems},
            "outputs_identical_across_trials": r.get("outputs_identical_across_trials"),
        }

    def finalize_completed(self, results) -> None:
        if not isinstance(results, dict):
            return
        for key in sorted(results, key=int):
            if key in self.finalized:
                continue
            n = int(key)
            self.store.set_cell(n, self.cell_from_result(n, results[key]))
            self.finalized.add(key)

    def recover_after_exception(self, exc: BaseException) -> None:
        """child の途中例外: 確定済みセルを results から回収し、実行中の文脈を失敗セルとして残す。"""
        frame = None
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code is self.child_code:
                frame = tb.tb_frame
            tb = tb.tb_next
        frame = frame or self.child_frame
        if frame is None:
            log("no bench_hf.child frame to recover cells from")
            return
        loc = frame.f_locals
        self.finalize_completed(loc.get("results"))
        n = loc.get("n")
        if isinstance(n, int) and str(n) not in self.finalized and n in self.prompt_ids:
            metrics = list(loc.get("trials") or [])
            trials, problems = self._trials_with_ids(n, metrics)
            self.store.set_cell(n, {
                "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
                "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
                "prompt_tokens": n,
                "prompt_ids": self.prompt_ids.get(n),
                "warmups": self.C.WARMUP,
                "trials": trials,
                "paths": [PATH_HF],
                "output_ids_capture": {"status": "ok" if not problems else "incomplete", "problems": problems},
            })
            self.finalized.add(str(n))


def prepare_hf_env() -> None:
    """bench_hf.parent が子へ渡す環境と同じもの（認証なし・オフライン・Hub kernels 無効）を自プロセスに設定する。"""
    env = C.sanitized_hf_env(HF_HOME)
    for k in C.HF_TOKEN_VARS:
        os.environ.pop(k, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = env["HF_HUB_DISABLE_IMPLICIT_TOKEN"]
    os.environ["HF_HOME"] = env["HF_HOME"]
    os.environ["USE_HUB_KERNELS"] = "NO"
    os.environ["HF_HUB_OFFLINE"] = "1"


def run_hf(store: ResultStore, contexts: list[int], smi_log: Path) -> int:
    prepare_hf_env()
    import bench_hf  # task/baseline/bench_hf.py（読み取り専用。parent は使わない）

    if Path(bench_hf.__file__).resolve() != HF_BENCH_PATH or bench_hf.C is not C:
        raise RuntimeError(f"unexpected bench_hf module {bench_hf.__file__}")
    store.doc["config"] = {**base_config(), "adapter": "bench_hf.child run as-is; ids captured via "
                           "common.build_prompt / common.trial_metrics wrappers",
                           "bench_hf_sha256": sha256_file(HF_BENCH_PATH)}
    store.doc["env"] = {**C.env_info(), "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
                        "use_hub_kernels": os.environ.get("USE_HUB_KERNELS")}
    store.save()
    tmp_result = store.path.with_name(store.path.name + ".baseline_result.tmp.json")
    tmp_result.unlink(missing_ok=True)
    cap = HFCapture(C, bench_hf.child, store, contexts)
    log(f"engine=hf contexts={contexts} child results -> {tmp_result} smi -> {smi_log}")
    try:
        with cap.installed():
            bench_hf.child(tmp_result, smi_log)
    except BaseException as e:
        log_exception("bench_hf.child raised", e)
        cap.recover_after_exception(e)
        raise
    doc = json.loads(tmp_result.read_text(encoding="utf-8"))
    cap.finalize_completed(doc["results"])
    missing = [n for n in contexts if str(n) not in cap.finalized]
    if missing:
        raise RuntimeError(f"bench_hf.child finished without results for contexts {missing}")
    if "baseline_result" in store.doc:
        store.doc.setdefault("baseline_results_previous_sessions", []).append(store.doc["baseline_result"])
    store.doc["baseline_result"] = doc
    store.doc["config"]["hf_child_config"] = doc.get("config")
    store.doc["env"].update({k: doc["env"].get(k) for k in ("torch", "torch_cuda", "transformers", "gpu")})
    store.doc["model_loaded_commit"] = doc.get("model_loaded_commit")
    store.save()
    tmp_result.unlink()
    if cap.problems:
        log(f"ERROR: {len(cap.problems)} id capture problem(s); see output_ids_capture in cells")
        return 3
    return 0


# ---------------------------------------------------------------------------------------------
# backbone / final: decode_greedy の TTFT 境界だけを一時ラッパーで記録する
# ---------------------------------------------------------------------------------------------

def int8_restored_check(model) -> dict:
    """final の eager 経路が INT8 パックから復元した BF16 重みで動いていることを確認する。"""
    packs = model.__dict__.get("_qwen_int8_backbone") or {}
    if len(packs) != 1:
        raise RuntimeError(f"expected one INT8 pack on the model, found {len(packs)}")
    pack = next(iter(packs.values()))
    swapped = sum(module._parameters["weight"] is restored for module, restored in pack.restored)
    if not pack.restored or swapped != len(pack.restored):
        raise RuntimeError(f"eager decode is not running on INT8-restored BF16 weights "
                           f"({swapped}/{len(pack.restored)} swapped)")
    dtypes = sorted({str(restored.dtype) for _, restored in pack.restored})
    return {"weights": "int8_restored_bf16", "restored_linear_count": len(pack.restored),
            "swapped_linear_count": swapped, "restored_dtypes": dtypes}


class BoundaryProbe:
    """decode_greedy 1 呼び出しの TTFT 境界を記録する一時ラッパー。

    - 静的経路: _StaticDecoder.stage_prefill の元処理（KV 移送と先頭トークン選択を含む）の直後に同期して時刻。
    - eager 経路: _decode の呼出中だけ backbone に forward pre-hook を付け、2 回目の forward の直前
      （= 先頭トークン選択の直後）に同期して時刻を取り、記録後に hook を外す。
    """

    def __init__(self, mod, *, sync, clock, weights_check=None):
        self.mod = mod
        self.sync = sync
        self.clock = clock
        self.weights_check = weights_check
        self.events = None

    @contextlib.contextmanager
    def installed(self):
        mod = self.mod
        cls = mod._StaticDecoder
        orig_stage = cls.__dict__["stage_prefill"]
        orig_decode = mod._decode
        events = {"static_first": None, "static_calls": 0, "decode_calls": []}
        probe = self

        def stage_prefill(state, out, length):
            result = orig_stage(state, out, length)
            probe.sync()
            events["static_first"] = probe.clock()
            events["static_calls"] += 1
            return result

        def _decode(model, head, input_ids, steps, eos_token_id, return_logits):
            call = {"head_is_none": head is None, "first_token_time": None, "forward_calls_seen": 0}
            events["decode_calls"].append(call)
            if probe.weights_check is not None:
                call["weights"] = probe.weights_check(model)
            handle = None

            def pre_hook(module, args):
                call["forward_calls_seen"] += 1
                if call["forward_calls_seen"] == 2:
                    probe.sync()
                    call["first_token_time"] = probe.clock()
                    handle.remove()

            handle = model.model.register_forward_pre_hook(pre_hook)
            try:
                return orig_decode(model, head, input_ids, steps, eos_token_id, return_logits)
            finally:
                handle.remove()

        self.events = events
        try:
            cls.stage_prefill = stage_prefill
            mod._decode = _decode
            yield events
        finally:
            cls.stage_prefill = orig_stage
            mod._decode = orig_decode

    def classify(self, t0: float, t1: float, prompt_tokens: int, steps: int) -> dict:
        """記録した事象から経路と TTFT を決める。想定外の経路は例外にする。"""
        ev = self.events
        limit = int(self.mod._MAX_CONTEXT)
        decision_length = prompt_tokens + steps
        calls = ev["decode_calls"]
        rec = {"total_ms": (t1 - t0) * 1000.0}
        if decision_length > limit:
            if ev["static_calls"] or len(calls) != 1 or not calls[0]["head_is_none"]:
                raise RuntimeError(f"expected eager decode for context limit, got static_calls="
                                   f"{ev['static_calls']} decode_calls={calls}")
            path = PATH_EAGER_CONTEXT_LIMIT
            first = calls[0]["first_token_time"]
            rec.update({"context_limit": limit, "decision_length": decision_length, "decode_called": True})
        elif ev["static_calls"] == 1 and not calls:
            path = PATH_STATIC
            first = ev["static_first"]
        elif ev["static_calls"] == 1 and len(calls) == 1 and calls[0]["head_is_none"]:
            # 静的経路の overflow で eager 再実行: 同じ開始時刻から eager の先頭有効トークンまで。
            path = PATH_EAGER_OVERFLOW
            first = calls[0]["first_token_time"]
            rec["static_attempt_first_token_ms"] = (ev["static_first"] - t0) * 1000.0
        else:
            raise RuntimeError(f"unexpected decode path: static_calls={ev['static_calls']} decode_calls={calls}")
        if first is None:
            raise RuntimeError(f"first-token boundary was not recorded on path {path}")
        rec["path"] = path
        rec["ttft_ms"] = (first - t0) * 1000.0
        for call in calls:
            if "weights" in call:
                rec["weights"] = call["weights"]
        return rec


def load_engine_module(engine: str):
    path = ENGINE_PATHS[engine]
    name = f"final_bench_{engine}_engine"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class NativeRunner:
    """decode_greedy を 128 固定・eos_token_id=None・return_logits=False で 1 回呼んで計時する。"""

    def __init__(self, mod, model, torch, probe: BoundaryProbe, clock=time.perf_counter):
        self.mod = mod
        self.model = model
        self.torch = torch
        self.probe = probe
        self.clock = clock

    def one_run(self, input_ids, prompt_tokens: int) -> dict:
        sync = self.torch.cuda.synchronize
        with self.probe.installed():
            sync()
            t0 = self.clock()
            out = self.mod.decode_greedy(self.model, input_ids, C.MAX_NEW_TOKENS,
                                         eos_token_id=None, return_logits=False)
            sync()
            t1 = self.clock()
        rec = self.probe.classify(t0, t1, prompt_tokens, C.MAX_NEW_TOKENS)
        # 出力 ID の CPU 回収は終了時刻の後に行う。
        if tuple(out.shape) != (1, C.MAX_NEW_TOKENS):
            raise RuntimeError(f"decode_greedy returned shape {tuple(out.shape)}, "
                               f"expected (1, {C.MAX_NEW_TOKENS})")
        rec["output_ids"] = [int(t) for t in out[0].tolist()]
        return rec


def run_native_cell(engine: str, n: int, tok, runner, torch, smi_log: Path, store: ResultStore) -> None:
    """1 文脈を計測してセルを保存する。失敗時は部分試行を持つ失敗セルを保存して例外を再送出する。"""
    warmups, trials, poller = [], [], None
    prompt_ids = None
    stage = "prompt"
    try:
        _, ids = C.build_prompt(tok, n)
        if len(ids) != n:
            raise RuntimeError(f"build_prompt returned {len(ids)} ids, expected {n}")
        prompt_ids = [int(t) for t in ids]
        log(f"[{n}] context start ({engine}): prompt ids {len(prompt_ids)}")
        input_ids = torch.tensor([prompt_ids], device="cuda")
        torch.cuda.empty_cache()
        stage = "warmup"
        for w in range(C.WARMUP):
            rec = runner.one_run(input_ids, n)
            warmups.append({k: v for k, v in rec.items() if k != "output_ids"})
            log(f"[{n}] warmup {w}: path={rec['path']} ttft_ms={rec['ttft_ms']:.2f} "
                f"total_ms={rec['total_ms']:.2f} gen={len(rec['output_ids'])}")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stage = "trial"
        with C.ComputeAppsPoller(interval_s=1.0, log_path=smi_log, label=f"[{engine}][{n}] during trials") as poller:
            for i in range(C.TRIALS):
                rec = runner.one_run(input_ids, n)
                m = C.trial_metrics(n, len(rec["output_ids"]), rec["ttft_ms"], rec["total_ms"])
                extra = {k: v for k, v in rec.items() if k not in m}
                trials.append({**m, **extra})
                log(f"[{n}] trial {i}: path={rec['path']} ttft_ms={m['ttft_ms']:.2f} total_ms={m['total_ms']:.2f} "
                    f"prefill_tok_s={m['prefill_tok_s']:.1f} decode_tok_s={m['decode_tok_s']:.2f}")
            peak_alloc = torch.cuda.max_memory_allocated() / 2**20
            peak_reserved = torch.cuda.max_memory_reserved() / 2**20
        stage = "aggregate"
        summary = C.summarize_compute_apps(poller.records, own_pid=os.getpid())
        cell = {
            "status": "ok",
            "prompt_tokens": n,
            "prompt_ids": prompt_ids,
            "warmups": C.WARMUP,
            "warmup_records": warmups,
            "trials": trials,
            "aggregate": C.aggregate(trials),
            "vram_peak_allocated_mib": peak_alloc,
            "vram_peak_reserved_mib": peak_reserved,
            "gpu_poll_summary": summary,
            "paths": sorted({t["path"] for t in trials}),
            "outputs_identical_across_trials": all(t["output_ids"] == trials[0]["output_ids"] for t in trials),
        }
        C.assert_finite(cell, f"cells.{n}")
        log(f"[{n}] median ttft_ms={cell['aggregate']['ttft_ms']['median']:.2f} "
            f"decode_tok_s={cell['aggregate']['decode_tok_s']['median']:.2f} paths={cell['paths']} "
            f"vram_peak_allocated_mib={peak_alloc:.1f} polls={summary['polls']} "
            f"with_other_apps={summary['polls_with_other_compute_apps']}")
    except BaseException as e:
        log_exception(f"[{n}] failed during {stage} (warmups={len(warmups)} trials={len(trials)})", e)
        cell = {
            "status": "failed",
            "reason": f"{type(e).__name__}: {e}",
            "failed_stage": stage,
            "traceback": "".join(traceback.format_exception(type(e), e, e.__traceback__)),
            "prompt_tokens": n,
            "prompt_ids": prompt_ids,
            "warmups": len(warmups),
            "warmup_records": warmups,
            "trials": trials,
        }
        if poller is not None:
            cell["gpu_poll_summary"] = C.summarize_compute_apps(poller.records, own_pid=os.getpid())
        store.set_cell(n, cell)
        raise
    store.set_cell(n, cell)


def run_native(engine: str, store: ResultStore, contexts: list[int], smi_log: Path) -> int:
    # INT8 の切り替えはモジュールの import 前に確定させる（final は import 前から 1、土台は解除）。
    if engine == "final":
        os.environ["QWEN_BACKBONE_INT8"] = "1"
    else:
        os.environ.pop("QWEN_BACKBONE_INT8", None)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    mod = load_engine_module(engine)
    import torch
    import transformers

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    if mod.MODEL_ID != C.MODEL_ID or mod.MODEL_REVISION != C.MODEL_REVISION:
        raise RuntimeError(f"{engine} module model {mod.MODEL_ID}@{mod.MODEL_REVISION} != "
                           f"{C.MODEL_ID}@{C.MODEL_REVISION}")
    model, tok = mod.load_model_and_tokenizer()
    if model.dtype != torch.bfloat16:
        raise RuntimeError(f"model dtype {model.dtype}, expected torch.bfloat16")
    gen_eos = model.generation_config.eos_token_id
    eos_ids = sorted({gen_eos} if isinstance(gen_eos, int) else set(gen_eos or []))
    path = ENGINE_PATHS[engine]
    store.doc["config"] = {
        **base_config(),
        "adapter": f"{path.relative_to(ROOT)}: load_model_and_tokenizer + decode_greedy("
                   f"max_new_tokens={C.MAX_NEW_TOKENS}, eos_token_id=None, return_logits=False)",
        "ignore_eos": "decode_greedy(eos_token_id=None): no EOS stop; greedy argmax keeps EOS logits",
        "eos_token_ids_reference": eos_ids,
        "module_path": str(path.relative_to(ROOT)),
        "module_sha256": sha256_file(path),
        "qwen_backbone_int8": os.environ.get("QWEN_BACKBONE_INT8"),
        "tf32": {"cuda_matmul": torch.backends.cuda.matmul.allow_tf32,
                 "cudnn": torch.backends.cudnn.allow_tf32},
        "static_context_limit": int(mod._MAX_CONTEXT),
        "timing": {
            "start": "torch.cuda.synchronize() then perf_counter before decode_greedy",
            "end": "torch.cuda.synchronize() then perf_counter after decode_greedy returns; "
                   "output ids copied to CPU afterwards",
            PATH_STATIC: "first token = right after the original _StaticDecoder.stage_prefill "
                         "(prefill KV staging + first-token selection) + synchronize",
            PATH_EAGER_OVERFLOW: "static overflow -> eager rerun; first token = pre-hook on the 2nd backbone "
                                 "forward inside _decode + synchronize, measured from the same start",
            PATH_EAGER_CONTEXT_LIMIT: "prompt+new > static limit -> _decode; first token = pre-hook on the 2nd "
                                      "backbone forward + synchronize",
        },
    }
    store.doc["env"] = {**C.env_info(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                        "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
                        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
                        "qwen_backbone_int8": os.environ.get("QWEN_BACKBONE_INT8")}
    store.doc["model_class"] = type(model).__name__
    store.save()
    log(f"engine={engine} module={path} model={type(model).__name__} int8={os.environ.get('QWEN_BACKBONE_INT8')} "
        f"contexts={contexts}")
    probe = BoundaryProbe(mod, sync=torch.cuda.synchronize, clock=time.perf_counter,
                          weights_check=int8_restored_check if engine == "final" else None)
    runner = NativeRunner(mod, model, torch, probe)
    for n in contexts:
        run_native_cell(engine, n, tok, runner, torch, smi_log, store)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Final benchmark measurement adapter (child process).")
    ap.add_argument("--engine", choices=ENGINES, required=True, help="measurement target")
    ap.add_argument("--output", type=Path, required=True, help="child result JSON (saved atomically per cell)")
    ap.add_argument("--smi-log", type=Path, required=True, help="nvidia-smi compute-apps raw log (appended)")
    ap.add_argument("--contexts", default=None,
                    help="comma-separated subset of 512,4096,32768 to run (default: all, in that order)")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        contexts = parse_contexts(a.contexts)
        store = ResultStore(a.output, a.engine, contexts)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    store.save()
    log(f"start engine={a.engine} contexts={contexts} output={a.output} smi_log={a.smi_log}")
    try:
        rc = run_hf(store, contexts, a.smi_log) if a.engine == "hf" else \
            run_native(a.engine, store, contexts, a.smi_log)
    except BaseException as e:
        log_exception("measurement aborted", e)
        store.finish("failed")
        return 1
    store.finish("ok" if rc == 0 else "incomplete")
    log(f"done engine={a.engine} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
