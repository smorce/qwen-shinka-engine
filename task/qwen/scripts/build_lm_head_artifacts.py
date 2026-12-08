"""LM head 二段選別用の基底・事前射影アーティファクトを生成する（BIGMOVES_DESIGN.md 2.2 節, Phase 1a）。

使い方（共有 venv の python で実行する）:
    $PY task/qwen/scripts/build_lm_head_artifacts.py [--out-dir DIR]

生成物（既定 ART = Path(sys.prefix).resolve().parent / "artifacts/lm_head_basis/<MODEL_REVISION>"）:
    Q_hidden.pt, Q_weight.pt, Q_rand.pt            FP32 [1024, 256]（列 = 基底ベクトル）
    <basis>/W64.pt, <basis>/W64_256.pt              BF16 [V, 64], [V, 192]（P = W @ Q の列分割）
    <basis>/rem_norm_{64,256}.pt                    FP32 [V]  ‖w_i − Q_k Q_kᵀ w_i‖ の上界
    <basis>/proj_err_{64,256}.pt                    FP32 [V]  射影値の BF16 丸め誤差等の上界
    manifest.json（写しを task/qwen/bigmoves/lm_head_manifest.json に置く）

保証する不等式（g = Q_kᵀ h、p̂_i は保存した BF16 射影値、Q_k は保存した FP32 基底そのもの）:
    |w_i·h − p̂_i·g| ≤ rem_norm_k[i]·‖h − Q_k g‖ + proj_err_k[i]·‖g‖
導出: p_i = Q_kᵀ w_i（FP64）とすると
    w_i·h − p_i·g = w_i·(h − Q_k g)
                  = (w_i − Q_k p_i)·(h − Q_k g) + p_i·((I − Q_kᵀQ_k) g)
よって |…| ≤ ‖w_i − Q_k p_i‖‖h − Q_k g‖ + ‖p_i‖·‖I − Q_kᵀQ_k‖₂·‖g‖。
これに |(p_i − p̂_i)·g| ≤ ‖p_i − p̂_i‖‖g‖ を足す。保存した FP32 基底は厳密な正規直交では
ないので、‖p_i‖·‖I − Q_kᵀQ_k‖₂ の項も proj_err に含めている（指示書の式への追加分）。
FP64 計算誤差の余白として、rem は ×(1+1e-4)+1e-6、proj_err は ×(1+1e-4)+1e-7 を足して
FP32 へ切り上げる。FP32 演算側の誤差余白は利用側（T4）で足す。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

QWEN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QWEN_DIR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from initial import MODEL_ID, MODEL_REVISION  # noqa: E402

VOCAB_SIZE = 248320
HIDDEN_SIZE = 1024
DIMS = (64, 256)
N_BASIS = 256
BASES = ("Q_hidden", "Q_weight", "Q_rand")
RAND_SEED = 20261208
SUBFILES = ("W64", "W64_256", "rem_norm_64", "rem_norm_256", "proj_err_64", "proj_err_256")
CALIB_PATH = QWEN_DIR / "scripts" / "calib_prompts.json"
MANIFEST_COPY = QWEN_DIR / "bigmoves" / "lm_head_manifest.json"
# 照合対象。verify_prompts.json は存在すれば必ず含める。
EXCLUDED_CANDIDATES = (
    QWEN_DIR / "prompts_evolve.json",
    QWEN_DIR / "prompts_holdout.json",
    QWEN_DIR / "scripts" / "verify_prompts.json",
)
GRAM = 40


def default_art_dir() -> Path:
    return Path(sys.prefix).resolve().parent / "artifacts" / "lm_head_basis" / MODEL_REVISION


def load_prompts(path: Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for p in data["prompts"]:
        if p["id"] in out:
            raise ValueError(f"{path}: duplicate id {p['id']}")
        out[p["id"]] = p["text"]
    return out


def grams(text: str) -> set[str]:
    t = re.sub(r"\s+", " ", text).strip().lower()
    return {t[i:i + GRAM] for i in range(max(1, len(t) - GRAM + 1))}


def excluded_files() -> list[Path]:
    return [p for p in EXCLUDED_CANDIDATES if p.exists()]


def overlap_problems(calib: dict[str, str], files: list[Path]) -> list[str]:
    """calib と他ファイルの ID 重複・本文重複（40文字部分文字列共有）を列挙する。"""
    problems: list[str] = []
    others: dict[str, tuple[str, str]] = {}
    for f in files:
        for pid, text in load_prompts(f).items():
            others[pid] = (f.name, text)
    for pid in sorted(set(calib) & set(others)):
        problems.append(f"id overlap: {pid} ({others[pid][0]})")
    gram_owner: dict[str, str] = {}
    for pid, (fname, text) in others.items():
        for g in grams(text):
            gram_owner.setdefault(g, f"{fname}:{pid}")
    for pid, text in calib.items():
        hits = {gram_owner[g] for g in grams(text) if g in gram_owner}
        if hits:
            problems.append(f"text overlap: {pid} vs {sorted(hits)}")
    return problems


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def round_up_f32(x64: torch.Tensor) -> torch.Tensor:
    """FP64 の非負値を、元の値以上になる最小の FP32 へ丸める。"""
    f = x64.to(torch.float32)
    low = f.to(torch.float64) < x64
    f = torch.where(low, torch.nextafter(f, torch.full_like(f, float("inf"))), f)
    assert bool((f.to(torch.float64) >= x64).all())
    return f


def top_eigvecs(m: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """対称行列の上位 k 固有ベクトル（固有値降順、列）。符号は絶対値最大成分が正になるよう固定。"""
    evals, evecs = torch.linalg.eigh(m)
    idx = torch.argsort(evals, descending=True)[:k]
    vals, vecs = evals[idx], evecs[:, idx]
    pivot = vecs.abs().argmax(dim=0)
    signs = torch.sign(vecs[pivot, torch.arange(k)])
    signs[signs == 0] = 1
    return vals, vecs * signs


@torch.inference_mode()
def collect_hidden(model, tokenizer, prompts: dict[str, str], max_new_tokens: int) -> torch.Tensor:
    """各プロンプトを greedy に max_new_tokens ステップ生成し、各ステップの h（次トークン決定に使う最終隠れ状態）を集める。

    ステップ 0 の h は prefill 出力の最終位置（= decode_greedy の1ステップ目が argmax する位置）。
    プロンプト途中位置の隠れ状態は使わない。
    """
    weight = model.lm_head.weight
    hs = []
    for n, (pid, text) in enumerate(prompts.items()):
        input_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
        cur, pkv = input_ids, None
        for _ in range(max_new_tokens):
            out = model.model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h = out.last_hidden_state[:, -1, :]
            hs.append(h.detach().to("cpu"))
            cur = F.linear(h, weight).argmax(dim=-1)[:, None]
        print(f"[calib] {n + 1}/{len(prompts)} {pid} prompt_tokens={input_ids.shape[1]}", flush=True)
    H = torch.cat(hs, dim=0)
    assert H.dtype == torch.bfloat16 and H.shape[1] == HIDDEN_SIZE
    return H


def ortho_err(q: torch.Tensor) -> float:
    q = q.to(torch.float64)
    return float((q.T @ q - torch.eye(q.shape[1], dtype=torch.float64)).abs().max())


def save(t: torch.Tensor, path: Path, art: Path, files: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = t.contiguous().clone()  # ビューのまま保存すると元ストレージ全体が書かれるため複製する
    torch.save(t, path)
    rel = path.relative_to(art).as_posix()
    files[rel] = {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "dtype": str(t.dtype),
        "shape": list(t.shape),
    }
    print(f"[save] {rel} {str(t.dtype)} {list(t.shape)}", flush=True)


def build_basis_files(name: str, q32: torch.Tensor, W64f: torch.Tensor, art: Path, files: dict) -> dict:
    q = q32.to(torch.float64)  # 保存した FP32 基底そのものを使って上界を作る
    P = W64f @ q  # [V, 256] FP64
    p_lo = P[:, :64].to(torch.bfloat16)
    p_hi = P[:, 64:256].to(torch.bfloat16)
    save(p_lo, art / name / "W64.pt", art, files)
    save(p_hi, art / name / "W64_256.pt", art, files)
    p_hat = torch.cat([p_lo, p_hi], dim=1).to(torch.float64)
    stats = {}
    for k in DIMS:
        qk = q[:, :k]
        pk = P[:, :k]
        rem = torch.empty(W64f.shape[0], dtype=torch.float64)
        for s in range(0, W64f.shape[0], 16384):
            e = s + 16384
            rem[s:e] = torch.linalg.vector_norm(W64f[s:e] - pk[s:e] @ qk.T, dim=1)
        ortho_spec = float(torch.linalg.matrix_norm(qk.T @ qk - torch.eye(k, dtype=torch.float64), ord=2))
        perr = torch.linalg.vector_norm(p_hat[:, :k] - pk, dim=1) + torch.linalg.vector_norm(pk, dim=1) * ortho_spec
        rem_u = round_up_f32(rem * (1 + 1e-4) + 1e-6)
        perr_u = round_up_f32(perr * (1 + 1e-4) + 1e-7)
        save(rem_u, art / name / f"rem_norm_{k}.pt", art, files)
        save(perr_u, art / name / f"proj_err_{k}.pt", art, files)
        stats[str(k)] = {
            "ortho_spectral_norm": ortho_spec,
            "rem_norm_mean": float(rem.mean()),
            "rem_norm_max": float(rem.max()),
            "proj_err_mean": float(perr.mean()),
            "proj_err_max": float(perr.max()),
        }
        print(f"[stats] {name} k={k} {stats[str(k)]}", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    art = (args.out_dir or default_art_dir()).resolve()

    # (e) 実行前のプロンプト重複検査
    calib = load_prompts(CALIB_PATH)
    ex_files = excluded_files()
    problems = overlap_problems(calib, ex_files)
    print(f"[check] calib={len(calib)} excluded_files={[p.name for p in ex_files]} problems={len(problems)}", flush=True)
    if problems:
        for p in problems:
            print(f"[check] {p}", file=sys.stderr)
        print("ERROR: calibration prompts overlap with evaluation prompts", file=sys.stderr)
        return 2
    max_new_tokens = json.loads(CALIB_PATH.read_text(encoding="utf-8"))["max_new_tokens"]

    from initial import load_model_and_tokenizer

    torch.backends.cuda.matmul.allow_tf32 = False
    model, tokenizer = load_model_and_tokenizer()
    assert model.config.vocab_size == VOCAB_SIZE, model.config.vocab_size
    assert model.lm_head.weight.shape == (VOCAB_SIZE, HIDDEN_SIZE), model.lm_head.weight.shape

    # (a) キャリブレーション
    H = collect_hidden(model, tokenizer, calib, max_new_tokens)
    n_steps = H.shape[0]
    print(f"[calib] N={n_steps}", flush=True)
    W64f = model.lm_head.weight.detach().to("cpu", torch.float64)
    del model
    torch.cuda.empty_cache()

    # (b) 3種の基底（CPU, FP64）
    Hd = H.to(torch.float64)
    M = (Hd.T @ Hd) / n_steps
    hid_vals, q_hidden = top_eigvecs(M, N_BASIS)
    w_vals, q_weight = top_eigvecs(W64f.T @ W64f, N_BASIS)
    gen = torch.Generator().manual_seed(RAND_SEED)
    q_rand, _ = torch.linalg.qr(torch.randn(HIDDEN_SIZE, N_BASIS, dtype=torch.float64, generator=gen))
    print(f"[basis] hidden eig top/256th={float(hid_vals[0]):.6g}/{float(hid_vals[-1]):.6g} "
          f"captured={float(hid_vals.sum() / torch.linalg.eigvalsh(M).sum()):.6f}", flush=True)
    print(f"[basis] weight eig top/256th={float(w_vals[0]):.6g}/{float(w_vals[-1]):.6g}", flush=True)

    art.mkdir(parents=True, exist_ok=True)
    files: dict = {}
    ortho: dict = {}
    stats: dict = {}
    for name, q in zip(BASES, (q_hidden, q_weight, q_rand)):
        q32 = q.to(torch.float32)
        ortho[name] = ortho_err(q32)
        print(f"[basis] {name} max|QtQ-I|={ortho[name]:.3e}", flush=True)
        if not ortho[name] < 1e-5:
            print(f"ERROR: {name} orthonormality error too large", file=sys.stderr)
            return 3
        save(q32, art / f"{name}.pt", art, files)
        stats[name] = build_basis_files(name, q32, W64f, art, files)

    assert len(files) == len(BASES) * (1 + len(SUBFILES)), sorted(files)
    manifest = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "vocab_size": VOCAB_SIZE,
        "hidden_size": HIDDEN_SIZE,
        "dims": list(DIMS),
        "bases": list(BASES),
        "calib_prompt_ids": list(calib),
        "calib_prompts_sha256": sha256_file(CALIB_PATH),
        "calib_steps": n_steps,
        "rand_seed": RAND_SEED,
        "orthonormality_err": ortho,
        "excluded_prompt_files": [p.relative_to(QWEN_DIR).as_posix() for p in ex_files],
        "bound_stats": stats,
        "files": dict(sorted(files.items())),
        "torch": torch.__version__,
        "command": " ".join([sys.executable, *sys.argv]),
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }
    text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    (art / "manifest.json").write_text(text, encoding="utf-8")
    MANIFEST_COPY.write_text(text, encoding="utf-8")
    print(f"[done] wrote {art / 'manifest.json'} and {MANIFEST_COPY}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
