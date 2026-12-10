#!/usr/bin/env python3
"""同日・同一 GPU の計測セッション（親プロセス）。HF → 土台 → 最終 を 1 個ずつ順に起動する。

使い方:
    python3 -B task/final_bench/run_session.py --python /path/to/.venv-hf/bin/python \
        [--native-python /path/to/task/qwen/.venv/bin/python] \
        --gpu-uuid GPU-xxxx --deadline 2026-12-10T10:25 [--resume]

- 対象ごとのインタープリタ（Session.interpreter_for）: hf は --python、backbone/final は --native-python
  （省略時は既存呼び出しとの互換のため --python）。プリフライトと measure.py の起動は同じ振り分けを使う。
  venv の bin/python はシンボリックリンクのまま渡し、実体のシステム Python に置き換えない。
  --native-python を明示した場合、backbone/final のプリフライトで transformers 5.9.0・torch 2.7.1+cu118 を要求する。
- プリフライトは対象単位（GPU の空きを確認してから CUDA を使う）。結果は raw/session.json の
  engines[対象名].environment に残し、失敗した対象は理由を記録して次の対象へ進む。

- 子は task/final_bench/measure.py --engine {hf,backbone,final} --output raw/E.json --smi-log raw/E.smi.log。
  同時に動く GPU 計測プロセスは常に 1 個（前の子の終了を待ってから次を起動）。
- 子の環境: 認証情報を外した HF_HOME（= 使用インタープリタの sys.prefix/hf-home）、HF_HUB_OFFLINE=1、
  USE_HUB_KERNELS=NO、PYTHONDONTWRITEBYTECODE=1、TZ=Asia/Tokyo、CUDA_VISIBLE_DEVICES=<GPU UUID>。
- セッション開始・各対象の起動前・終了後に nvidia-smi の生出力と compute 一覧を記録する。
  指定 GPU に他の compute プロセスがあれば起動を待ち、期限まで消えなければその対象を未測定とする
  （他プロセスは終了させない）。
- 子の stdout/stderr は時刻付きで raw/E.log へ逐次追記。raw/session.json に実行順・日時・GPU・環境・
  各対象と未測定セルの理由・ログパスを保存する。
- --resume: 既存の session.json と子 JSON を残したまま、子 JSON にセルが無い（未着手）文脈だけを実行する。
  ログは追記のみで、完了試行・失敗ログを上書きしない。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = HERE / "raw"
MEASURE = HERE / "measure.py"
ENGINES = ("hf", "backbone", "final")
CONTEXTS = (512, 4096, 32768)
TZ = ZoneInfo("Asia/Tokyo")
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
MODEL_ID = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
HF_TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_CACHE",
                 "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE", "HF_XET_CACHE")
# measure.py の HF 側は子インタープリタの sys.prefix/hf-home を使う（ベースライン配下の .venv-hf は参照しない）。
NATIVE_ENGINES = ("backbone", "final")
# --native-python を明示したときに土台・最終で要求する版数（静的デコーダが前提とする組み合わせ）。
NATIVE_REQUIRED = {"transformers": "5.9.0", "torch": "2.7.1+cu118"}

# 対象単位のプリフライト。パッケージ版数は importlib.metadata で（torch 等の import・モデル読込より前に）記録し、
# 取得できなかった項目は unavailable_reasons に理由を残す。各段階は独立に失敗を記録する。
PREFLIGHT_CODE = r"""
import json, os, sys
res = {"python": sys.version, "executable": sys.executable, "prefix": sys.prefix, "unavailable_reasons": {}}
try:
    import importlib.metadata as md
    res["packages"] = {d.metadata["Name"]: d.version for d in md.distributions()}
except Exception as e:
    res["packages"] = None
    res["unavailable_reasons"]["packages"] = f"{type(e).__name__}: {e}"
for name in ("torch", "transformers", "huggingface_hub", "triton"):
    try:
        res.setdefault("package_versions", {})[name] = md.version(name)
    except Exception as e:
        res.setdefault("package_versions", {})[name] = None
        res["unavailable_reasons"][f"package_versions.{name}"] = f"{type(e).__name__}: {e}"
res["revision_resolution"] = {}
try:
    from huggingface_hub import snapshot_download
except Exception as e:
    snapshot_download = None
    res["unavailable_reasons"]["revision_resolution"] = f"huggingface_hub import failed: {type(e).__name__}: {e}"
for label, home in (("sys.prefix/hf-home", os.path.join(sys.prefix, "hf-home")), ("hf_adapter_HF_HOME", os.path.join(sys.prefix, "hf-home"))):
    if snapshot_download is None:
        res["revision_resolution"][label] = {"hf_home": home, "ok": False, "error": "huggingface_hub unavailable"}
        continue
    os.environ["HF_HOME"] = home
    try:
        p = snapshot_download(sys.argv[2], revision=sys.argv[3], local_files_only=True, token=False,
                              cache_dir=os.path.join(home, "hub"))
        res["revision_resolution"][label] = {"hf_home": home, "realpath": os.path.realpath(home), "snapshot": p,
            "ok": os.path.basename(p) == sys.argv[3], "token_file": os.path.exists(os.path.join(home, "token"))}
    except Exception as e:
        res["revision_resolution"][label] = {"hf_home": home, "ok": False, "error": f"{type(e).__name__}: {e}"}
try:
    import transformers
    res["transformers"] = transformers.__version__
except Exception as e:
    res["transformers"] = None
    res["unavailable_reasons"]["transformers"] = f"import failed: {type(e).__name__}: {e}"
try:
    import torch
    res.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
    res.update(cuda_available=torch.cuda.is_available(), device_count=torch.cuda.device_count())
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        res.update(device_name=pr.name, device_uuid="GPU-" + str(getattr(pr, "uuid", "")),
                   device_total_mib=pr.total_memory / 2**20)
except Exception as e:
    for k in ("torch", "torch_cuda", "cuda_available", "device_count"):
        res.setdefault(k, None)
        res["unavailable_reasons"].setdefault(k, f"torch import/CUDA query failed: {type(e).__name__}: {e}")
print("PREFLIGHT_JSON " + json.dumps(res))
"""


def now() -> str:
    return dt.datetime.now(TZ).isoformat(timespec="seconds")


def stamp() -> str:
    return dt.datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+09:00"


def run(cmd, timeout=60, **kw) -> dict:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)
        return {"cmd": " ".join(map(str, cmd)), "returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    except Exception as e:  # noqa: BLE001
        return {"cmd": " ".join(map(str, cmd)), "returncode": None, "stdout": "", "stderr": repr(e)}


def sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append(path: Path, text: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")
        f.flush()
        os.fsync(f.fileno())


class Session:
    def __init__(self, args):
        self.a = args
        self.path = RAW / "session.json"
        self.deadline = dt.datetime.fromisoformat(args.deadline)
        if self.deadline.tzinfo is None:
            self.deadline = self.deadline.replace(tzinfo=TZ)
        if args.resume:
            self.doc = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            existing = [p.name for p in RAW.glob("*") if p.name != ".gitkeep"] if RAW.exists() else []
            if existing:
                raise SystemExit(f"raw/ already holds {existing}; use --resume (never overwrite)")
            RAW.mkdir(parents=True, exist_ok=True)
            self.doc = {"session_id": f"{dt.datetime.now(TZ):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}",
                        "timezone": "Asia/Tokyo", "started_at": now(), "finished_at": None,
                        "order": list(ENGINES), "runs": [], "hardware": {}, "environment": {},
                        "nvidia_smi_snapshots": [], "engines": {}}
        self.run = {"started_at": now(), "argv": sys.argv, "pid": os.getpid(), "deadline": self.deadline.isoformat(),
                    "resume": bool(args.resume), "source": self.source_info(), "events": []}
        self.doc["runs"].append(self.run)
        self.prefixes: dict[str, str | None] = {}
        self.save()

    def save(self):
        atomic_json(self.path, self.doc)

    def event(self, msg: str, engine: str | None = None):
        line = f"[session {stamp()}] {msg}"
        print(line, flush=True)
        self.run["events"].append({"time": now(), "engine": engine, "msg": msg})
        if engine:
            append(RAW / f"{engine}.log", line)
        self.save()

    def source_info(self) -> dict:
        head = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"])["stdout"].strip()
        dirty = run(["git", "-C", str(ROOT), "status", "--porcelain", "--", ".", ":(exclude)task/final_bench/raw",
                     ":(exclude)task/final_bench/FINAL_BENCH.json", ":(exclude)task/final_bench/FINAL_BENCH.md"])
        files = ["task/final_bench/run_session.py", "task/final_bench/measure.py", "task/final_bench/report.py",
                 "task/baseline/bench_hf.py", "task/baseline/common.py", "task/baseline/prompts.json",
                 "task/qwen_backbone/candidate_phase3.py", "task/qwen_deltanet/initial.py"]
        return {"git_head": head, "git_status_porcelain": dirty["stdout"],
                "sha256": {f: sha256(ROOT / f) for f in files}}

    # --- nvidia-smi -----------------------------------------------------------------------------
    def smi_snapshot(self, label: str, engine: str | None = None) -> dict:
        full = run([NVIDIA_SMI])
        apps = run([NVIDIA_SMI, "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv"])
        snap = {"time": now(), "label": label, "engine": engine, "nvidia_smi": full, "compute_apps": apps,
                "other_compute_apps_on_gpu": self.other_apps(apps)}
        self.doc["nvidia_smi_snapshots"].append(snap)
        if engine:
            for rec in (full, apps):
                append(RAW / f"{engine}.smi.log", f"=== {snap['time']} [session] {label} {rec['cmd']} "
                                                  f"(rc={rec['returncode']}) ===\n{rec['stdout']}{rec['stderr']}")
        self.save()
        return snap

    def other_apps(self, apps: dict, own_pids=()) -> list[str] | None:
        if apps.get("returncode") != 0:
            return None
        rows = [r.strip() for r in apps["stdout"].splitlines()[1:] if r.strip()]
        out = []
        for r in rows:
            cols = [c.strip() for c in r.split(",")]
            if cols[-1] != self.a.gpu_uuid:
                continue
            if cols[0] in {str(p) for p in own_pids}:
                continue
            out.append(r)
        return out

    def hardware(self):
        q = run([NVIDIA_SMI, f"--id={self.a.gpu_uuid}", "--query-gpu=uuid,name,memory.total,driver_version",
                 "--format=csv,noheader,nounits"])
        full = run([NVIDIA_SMI])
        hw = {"unavailable_reasons": {}, "query": q}
        if q["returncode"] == 0 and q["stdout"].strip():
            u, name, mem, drv = [c.strip() for c in q["stdout"].strip().splitlines()[0].split(",")]
            hw.update(gpu_uuid=u, gpu_name=name, gpu_memory_total_mib=int(mem), driver_version=drv)
        else:
            for k in ("gpu_uuid", "gpu_name", "gpu_memory_total_mib", "driver_version"):
                hw[k] = None
                hw["unavailable_reasons"][k] = f"nvidia-smi query failed: {q['stderr'].strip()}"
        cuda = None
        for line in full["stdout"].splitlines():
            if "CUDA Version:" in line:
                cuda = line.split("CUDA Version:")[1].split("|")[0].strip()
        hw["cuda_version"] = cuda
        if cuda is None:
            hw["unavailable_reasons"]["cuda_version"] = "CUDA Version not found in nvidia-smi header"
        if self.doc["hardware"] and self.doc["hardware"].get("gpu_uuid") != hw.get("gpu_uuid"):
            raise SystemExit(f"GPU changed since the session start: {self.doc['hardware'].get('gpu_uuid')} "
                             f"!= {hw.get('gpu_uuid')}")
        if not self.doc["hardware"]:
            self.doc["hardware"] = hw
        self.run["hardware_check"] = hw
        self.save()

    # --- 子の環境 --------------------------------------------------------------------------------
    def interpreter_for(self, engine: str) -> str:
        """対象ごとのインタープリタ。hf は --python、土台・最終は --native-python（省略時は --python）。
        シンボリックリンクは解決しない（venv の bin/python をそのまま使う）。"""
        if engine in NATIVE_ENGINES and getattr(self.a, "native_python", None):
            return self.a.native_python
        return self.a.python

    def child_env(self, prefix: str | None = None) -> dict:
        env = dict(os.environ)
        for k in HF_TOKEN_VARS + ("QWEN_BACKBONE_INT8", "LM_HEAD_ARTIFACTS_DIR", "PYTHONPATH"):
            env.pop(k, None)
        env.update({"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_OFFLINE": "1", "USE_HUB_KERNELS": "NO",
                    "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "TZ": "Asia/Tokyo",
                    "CUDA_VISIBLE_DEVICES": self.a.gpu_uuid, "TRANSFORMERS_OFFLINE": "1"})
        env["HF_HOME"] = str(Path(prefix) / "hf-home") if prefix else env.get("HF_HOME", "")
        return env

    def preflight(self, e: str) -> bool:
        """対象 e のインタープリタで版数と固定リビジョンのオフライン解決（sys.prefix/hf-home）を確かめ、
        engines[e].environment に記録する。問題があれば False（理由は environment.problems）。"""
        interp = self.interpreter_for(e)
        env = self.child_env()
        r = run([interp, "-B", "-c", PREFLIGHT_CODE, "", MODEL_ID, MODEL_REVISION],
                timeout=300, env=env, cwd=str(ROOT))
        info = None
        for line in r["stdout"].splitlines():
            if line.startswith("PREFLIGHT_JSON "):
                info = json.loads(line[len("PREFLIGHT_JSON "):])
        problems = []
        if info is None:
            problems.append(f"preflight failed rc={r['returncode']}: {r['stderr'][-2000:]}")
        else:
            for k, v in info["revision_resolution"].items():
                if not v.get("ok"):
                    problems.append(f"fixed revision not resolvable offline via {k}: {v}")
                if v.get("token_file"):
                    problems.append(f"{k} holds a token file")
            if info.get("device_count") != 1 or info.get("device_uuid") != self.a.gpu_uuid:
                problems.append(f"CUDA sees {info.get('device_count')} device(s) uuid={info.get('device_uuid')}, "
                                f"expected exactly {self.a.gpu_uuid}")
            if e in NATIVE_ENGINES and getattr(self.a, "native_python", None):
                for k, want in NATIVE_REQUIRED.items():
                    got = info.get(k) or (info.get("package_versions") or {}).get(k)
                    if got != want:
                        problems.append(f"{k} {got!r} != required {want!r} for {e} (--native-python {interp})")
        prefix = info["prefix"] if info is not None else None
        env_doc = {"engine": e, "checked_at": now(), "interpreter": interp,
                   "python": (info or {}).get("python"), "torch": (info or {}).get("torch"),
                   "transformers": (info or {}).get("transformers"),
                   "unavailable_reasons": {},
                   "required": dict(NATIVE_REQUIRED) if e in NATIVE_ENGINES and getattr(self.a, "native_python", None)
                   else {},
                   "preflight": info, "preflight_stderr": r["stderr"][-4000:],
                   "preflight_returncode": r["returncode"], "problems": problems, "ok": not problems,
                   "child_env": {k: env.get(k) for k in ("HF_HOME", "HF_HUB_OFFLINE", "USE_HUB_KERNELS",
                                                         "PYTHONDONTWRITEBYTECODE", "HF_HUB_DISABLE_IMPLICIT_TOKEN",
                                                         "TZ", "CUDA_VISIBLE_DEVICES", "TRANSFORMERS_OFFLINE")},
                   "token_vars_removed": list(HF_TOKEN_VARS),
                   "hf_adapter_HF_HOME": None, "hf_adapter_HF_HOME_realpath": None}
        for k in ("python", "torch", "transformers"):
            if env_doc[k] is None:
                env_doc["unavailable_reasons"][k] = ((info or {}).get("unavailable_reasons") or {}).get(k) or (
                    f"preflight produced no result (rc={r['returncode']})" if info is None else "not reported")
        if prefix is not None:
            env_doc["child_env"]["HF_HOME"] = str(Path(prefix) / "hf-home")
            env_doc["hf_adapter_HF_HOME"] = env_doc["child_env"]["HF_HOME"]
            env_doc["hf_adapter_HF_HOME_realpath"] = os.path.realpath(env_doc["hf_adapter_HF_HOME"])
        self.prefixes[e] = prefix
        self.run.setdefault("environments", {})[e] = env_doc
        self.engine_entry(e)["environment"] = env_doc
        if not self.doc["environment"]:
            self.doc["environment"] = env_doc
        self.save()
        return not problems

    # --- 対象 ------------------------------------------------------------------------------------
    def engine_entry(self, e: str) -> dict:
        return self.doc["engines"].setdefault(e, {
            "engine": e, "json": f"raw/{e}.json", "log": f"raw/{e}.log", "smi_log": f"raw/{e}.smi.log",
            "attempts": [], "context_reasons": {}})

    def pending_contexts(self, e: str) -> list[int]:
        p = RAW / f"{e}.json"
        if not p.exists():
            return list(CONTEXTS)
        cells = json.loads(p.read_text(encoding="utf-8")).get("cells", {})
        return [n for n in CONTEXTS if str(n) not in cells]

    def wait_gpu_free(self, e: str) -> tuple[bool, str]:
        first = None
        while True:
            apps = run([NVIDIA_SMI, "--query-compute-apps=pid,process_name,used_gpu_memory,gpu_uuid", "--format=csv"])
            append(RAW / f"{e}.smi.log", f"=== {now()} [session] pre-launch wait {apps['cmd']} "
                                         f"(rc={apps['returncode']}) ===\n{apps['stdout']}{apps['stderr']}")
            others = self.other_apps(apps)
            if others == []:
                return True, ""
            first = first or now()
            what = "nvidia-smi compute-apps query failed" if others is None else f"other compute processes {others}"
            if dt.datetime.now(TZ) >= self.deadline:
                return False, (f"external interference: {what} on {self.a.gpu_uuid} before launch; waited from "
                               f"{first} until the session deadline {self.deadline.isoformat()} (not killed)")
            waits = getattr(self, "_waits", 0)
            if waits % max(1, int(60 / self.a.wait_poll_s)) == 0:  # 1 分ごとに要約（生出力は毎回 smi.log へ）
                self.event(f"{e}: {what}; waiting before launch (since {first}, poll {self.a.wait_poll_s}s)", e)
            self._waits = waits + 1
            time.sleep(self.a.wait_poll_s)

    def launch(self, e: str, contexts: list[int]) -> dict:
        cmd = [self.interpreter_for(e), "-B", str(MEASURE.relative_to(ROOT)), "--engine", e,
               "--output", str((RAW / f"{e}.json").relative_to(ROOT)),
               "--smi-log", str((RAW / f"{e}.smi.log").relative_to(ROOT))]
        if contexts != list(CONTEXTS):
            cmd += ["--contexts", ",".join(map(str, contexts))]
        att = {"started_at": now(), "cmd": cmd, "contexts": contexts}
        self.engine_entry(e)["attempts"].append(att)
        self.event(f"{e}: launch {' '.join(cmd)}", e)
        logf = open(RAW / f"{e}.log", "a", encoding="utf-8")
        lock = threading.Lock()
        proc = subprocess.Popen(cmd, cwd=str(ROOT), env=self.child_env(self.prefixes.get(e)), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, errors="replace", bufsize=1)
        att["pid"] = proc.pid
        self.save()

        def pump(stream, tag):
            for line in stream:
                with lock:
                    logf.write(f"{stamp()} {tag} {line if line.endswith(chr(10)) else line + chr(10)}")
                    logf.flush()

        threads = [threading.Thread(target=pump, args=(proc.stdout, "OUT"), daemon=True),
                   threading.Thread(target=pump, args=(proc.stderr, "ERR"), daemon=True)]
        for t in threads:
            t.start()
        killed = None
        while proc.poll() is None:
            if dt.datetime.now(TZ) >= self.deadline:
                killed = "deadline"
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            time.sleep(1)
        rc = proc.wait()
        for t in threads:
            t.join(10)
        logf.close()
        att.update(finished_at=now(), returncode=rc, stopped_by=killed)
        self.event(f"{e}: child exited rc={rc}" + (f" (terminated: {killed})" if killed else ""), e)
        return att

    def classify(self, e: str, att: dict | None, fallback: str | None):
        """未測定セルの具体的理由を context_reasons に残す（子 JSON の失敗セルは子の理由を写す）。"""
        ent = self.engine_entry(e)
        p = RAW / f"{e}.json"
        cells = json.loads(p.read_text(encoding="utf-8")).get("cells", {}) if p.exists() else {}
        for n in CONTEXTS:
            c = cells.get(str(n))
            if c is None:
                if fallback:
                    why = fallback
                elif att and att.get("stopped_by") == "deadline":
                    why = f"not measured: child terminated at the session deadline (rc={att['returncode']})"
                elif att:
                    why = (f"not measured: child exited rc={att['returncode']} before this context "
                           f"(see raw/{e}.log)")
                else:
                    why = "not measured: child was not launched"
                ent["context_reasons"][str(n)] = why
            elif c.get("status") != "ok":
                ent["context_reasons"][str(n)] = f"failed: {c.get('reason')} (see raw/{e}.log)"
            else:
                s = c.get("gpu_poll_summary") or {}
                if s.get("polls_with_other_compute_apps"):
                    ent["context_reasons"][str(n)] = (
                        f"interference: other compute processes in {s['polls_with_other_compute_apps']}/"
                        f"{s.get('polls')} polls during trials; numbers kept as evidence only (see raw/{e}.smi.log)")
                else:
                    ent["context_reasons"].pop(str(n), None)
                if s.get("polls") and not s.get("polls_listing_own_pid"):
                    ent.setdefault("observation_limits", {})[str(n)] = (
                        "nvidia-smi never listed the measuring PID (WSL): other processes may be invisible")
        if att:
            ent["started_at"] = ent["attempts"][0]["started_at"]
            ent["finished_at"] = att["finished_at"]
            ent["returncode"] = att["returncode"]
            ent["pid"] = att["pid"]
        ok = [n for n in CONTEXTS if (cells.get(str(n)) or {}).get("status") == "ok"
              and str(n) not in ent["context_reasons"]]
        ent["status"] = "ok" if len(ok) == len(CONTEXTS) else ("partial" if ok else "not_measured")
        ent["reason"] = None if ent["status"] == "ok" else "; ".join(
            f"{k}: {v}" for k, v in sorted(ent["context_reasons"].items(), key=lambda kv: int(kv[0])))
        self.save()

    def main(self) -> int:
        self.event(f"session start (resume={self.a.resume}) deadline={self.deadline.isoformat()}")
        self.hardware()
        self.smi_snapshot("session start")
        for e in self.a.engines.split(","):
            self.engine_entry(e)
            todo = self.pending_contexts(e)
            if not todo:
                self.event(f"{e}: no pending contexts; skipped", e)
                continue
            # CUDA を使うプリフライトの前に GPU の空きを確認する
            self.smi_snapshot("before preflight", e)
            free, why = self.wait_gpu_free(e)
            if not free:
                self.event(f"{e}: {why}", e)
                self.classify(e, None, "not measured: " + why)
                continue
            self.event(f"{e}: preflight with {self.interpreter_for(e)}", e)
            if not self.preflight(e):
                why = (f"environment failure before launch ({self.interpreter_for(e)}): "
                       f"{self.engine_entry(e)['environment']['problems']}")
                self.event(f"{e}: {why}", e)
                self.classify(e, None, why)
                continue
            # 計測子プロセスの起動直前にも空きを確認する
            self.smi_snapshot("before launch", e)
            free, why = self.wait_gpu_free(e)
            if not free:
                self.event(f"{e}: {why}", e)
                self.classify(e, None, "not measured: " + why)
                continue
            att = self.launch(e, todo)
            self.smi_snapshot("after child exit", e)
            self.classify(e, att, None)
        self.smi_snapshot("session end")
        self.doc["finished_at"] = now()
        self.run["finished_at"] = self.doc["finished_at"]
        self.event("session end")
        return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run the same-day, same-GPU measurement session (HF -> backbone -> final).")
    ap.add_argument("--python", required=True, help="interpreter for the hf target (and for backbone/final when "
                                                     "--native-python is omitted)")
    ap.add_argument("--native-python", default=None,
                    help="interpreter for backbone/final (default: --python); when given, their preflight requires "
                         f"transformers {NATIVE_REQUIRED['transformers']} and torch {NATIVE_REQUIRED['torch']}")
    ap.add_argument("--gpu-uuid", required=True, help="GPU UUID (nvidia-smi -L), also set as CUDA_VISIBLE_DEVICES")
    ap.add_argument("--deadline", required=True, help="ISO time (Asia/Tokyo if no offset); stop launching/kill after")
    ap.add_argument("--engines", default=",".join(ENGINES), help="comma list, order kept (default hf,backbone,final)")
    ap.add_argument("--wait-poll-s", type=float, default=5.0, help="poll interval while waiting for other processes")
    ap.add_argument("--resume", action="store_true", help="run only contexts with no cell yet; append to raw logs")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if [e for e in a.engines.split(",") if e not in ENGINES]:
        raise SystemExit(f"unknown engine in {a.engines}")
    return Session(a).main()


if __name__ == "__main__":
    sys.exit(main())
