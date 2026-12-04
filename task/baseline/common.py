"""ベースライン共通仕様（HF / vLLM / SGLang で共有）。

トップレベルは標準ライブラリのみを import する（各エンジンの venv から読めるようにするため）。
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

BASELINE_DIR = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3.5-0.8B"
# 計測に使う Hub リビジョン（コミット）を固定する。setup_hf.sh の取得とベンチの読み込みで同じ値を使う。
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
DTYPE = "bfloat16"
BATCH_SIZE = 1
DO_SAMPLE = False  # greedy
MAX_NEW_TOKENS = 128  # EOS を無視して常に 128 トークン生成する
CONTEXT_LENGTHS = [512, 4096, 32768]
WARMUP = 2
TRIALS = 5
NVIDIA_SMI = "/usr/lib/wsl/lib/nvidia-smi"
COMPUTE_APPS_QUERY = [NVIDIA_SMI, "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv"]
HF_TOKEN_VARS = [
    "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "HF_MODULES_CACHE",
]


def sanitized_hf_env(hf_home: str | os.PathLike, base: dict | None = None) -> dict:
    """HF Hub へ保存済みトークンを送らない環境変数一式を返す（トークン無しの専用 HF_HOME）。"""
    env = dict(os.environ if base is None else base)
    for k in HF_TOKEN_VARS:
        env.pop(k, None)
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    env["HF_HOME"] = str(hf_home)
    return env


def hf_env_report(env: dict | None = None) -> dict:
    env = os.environ if env is None else env
    hf_home = env.get("HF_HOME", "")
    rep = {k: ("<set>" if k in env else "<unset>") for k in HF_TOKEN_VARS}
    rep["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "<unset>")
    rep["HF_HOME"] = hf_home
    rep["HF_HOME/token"] = "present" if hf_home and Path(hf_home, "token").exists() else "absent"
    return rep


def load_prompts(path: str | os.PathLike = BASELINE_DIR / "prompts.json") -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_prompt(tokenizer, target_tokens: int, prompts: dict | None = None) -> tuple[str, list[int]]:
    """prefix + filler（先頭 k トークン分）+ suffix を、再トークナイズ後ちょうど target_tokens になるよう整形する。

    決定的: 同じトークナイザ・prompts.json なら常に同じ文字列とトークン列を返す。
    戻り値の token ids は返す文字列を add_special_tokens=False で encode した結果そのもの。
    """
    p = load_prompts() if prompts is None else prompts
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)  # noqa: E731
    fixed = len(enc(p["prefix"])) + len(enc(p["suffix"]))
    filler_ids = enc(p["filler"])
    need = target_tokens - fixed
    if need <= 0:
        raise ValueError(f"target_tokens={target_tokens} too small (prefix+suffix={fixed})")
    pool = filler_ids * (need // len(filler_ids) + 2)

    def make(k: int) -> tuple[str, list[int]]:
        text = p["prefix"] + tokenizer.decode(pool[:k]) + p["suffix"]
        return text, enc(text)

    k, seen = need, set()
    while k not in seen:
        seen.add(k)
        text, ids = make(k)
        if len(ids) == target_tokens:
            return text, ids
        k += target_tokens - len(ids)
    # 境界でのマージ等で振動した場合は 1 トークンずつ探索する
    for k in range(max(1, need - 64), need + 64):
        text, ids = make(k)
        if len(ids) == target_tokens:
            return text, ids
    raise RuntimeError(f"could not build prompt of exactly {target_tokens} tokens")


def summarize(samples: list[float]) -> dict:
    xs = sorted(samples)
    q = statistics.quantiles(xs, n=4, method="inclusive") if len(xs) >= 2 else [xs[0]] * 3
    return {
        "median": statistics.median(xs),
        "iqr": q[2] - q[0],
        "q1": q[0],
        "q3": q[2],
        "mean": statistics.fmean(xs),
        "std": statistics.stdev(xs) if len(xs) >= 2 else 0.0,
        "min": xs[0],
        "max": xs[-1],
        "samples": list(samples),
    }


def trial_metrics(prompt_tokens: int, generated_tokens: int, ttft_ms: float, total_ms: float) -> dict:
    """ttft_ms: 開始〜1トークン目生成完了（cuda synchronize 込み）, total_ms: 開始〜全トークン生成完了。"""
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "prefill_tok_s": prompt_tokens / (ttft_ms / 1000.0),
        "decode_tok_s": (generated_tokens - 1) / ((total_ms - ttft_ms) / 1000.0),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
    }


def aggregate(trials: list[dict]) -> dict:
    return {k: summarize([t[k] for t in trials]) for k in ("ttft_ms", "prefill_tok_s", "decode_tok_s", "total_ms")}


def run_cmd(cmd: list[str], timeout: float = 30) -> dict:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"cmd": " ".join(cmd), "returncode": r.returncode, "stdout": r.stdout, "stderr": r.stderr}
    except Exception as e:  # noqa: BLE001
        return {"cmd": " ".join(cmd), "returncode": None, "stdout": "", "stderr": repr(e)}


def compute_apps() -> dict:
    out = run_cmd(COMPUTE_APPS_QUERY)
    out["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return out


def compute_apps_rows(rec: dict) -> list[str] | None:
    """compute_apps() の記録からヘッダを除いたプロセス行を返す。照会に失敗した場合は None（取得不能）。"""
    if rec.get("returncode") != 0:
        return None
    return [l.strip() for l in rec["stdout"].splitlines()[1:] if l.strip()]


def summarize_compute_apps(records: list[dict], own_pid: int | None = None) -> dict:
    """計測中の compute-apps 照会を要約する。own_pid（計測プロセス自身）の行と他プロセスの行を分け、
    検出された行は加工せずそのまま残す。照会失敗は polls_unavailable（取得不能）として数える。"""
    def is_own(row: str) -> bool:
        return own_pid is not None and row.split(",", 1)[0].strip() == str(own_pid)

    rows = [compute_apps_rows(r) for r in records]
    others = [{"time": rec["time"], "rows": [x for x in r if not is_own(x)]} for rec, r in zip(records, rows) if r]
    others = [o for o in others if o["rows"]]
    return {
        "own_pid": own_pid,
        "polls": len(records),
        "polls_unavailable": sum(r is None for r in rows),
        "polls_listing_own_pid": sum(1 for r in rows if r and any(is_own(x) for x in r)),
        "polls_with_other_compute_apps": len(others),
        "other_compute_apps": others,
    }


def append_smi_log(log_path: str | os.PathLike, rec: dict, label: str = "") -> None:
    """compute_apps() の記録（nvidia-smi の生出力）を見出し付きでファイルへ追記し、即 flush する。"""
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"=== {rec['time']} {label} {rec['cmd']} (rc={rec['returncode']}) ===\n")
        f.write(rec["stdout"] + rec["stderr"])
        if not (rec["stdout"] + rec["stderr"]).endswith("\n"):
            f.write("\n")
        f.flush()
        os.fsync(f.fileno())


class ComputeAppsPoller:
    """計測中に nvidia-smi --query-compute-apps を一定間隔で記録する。
    log_path を渡すと、各照会の生出力をメモリ保持に加えてそのファイルへ逐次追記・flush する。"""

    def __init__(self, interval_s: float = 1.0, log_path: str | os.PathLike | None = None, label: str = ""):
        self.interval_s = interval_s
        self.log_path = log_path
        self.label = label
        self.records: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _poll(self):
        rec = compute_apps()
        self.records.append(rec)
        if self.log_path is not None:
            append_smi_log(self.log_path, rec, self.label)

    def _run(self):
        while True:
            self._poll()
            if self._stop.wait(self.interval_s):
                break

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._poll()


def env_info() -> dict:
    git = run_cmd(["git", "-C", str(BASELINE_DIR), "rev-parse", "HEAD"])
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "git_commit": git["stdout"].strip(),
        "nvidia_smi_driver": run_cmd([NVIDIA_SMI, "--query-gpu=name,driver_version,memory.total,memory.used",
                                      "--format=csv"])["stdout"],
        "hf_env": hf_env_report(),
    }


def assert_finite(obj, path="results"):
    import math
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite value at {path}: {obj}")
