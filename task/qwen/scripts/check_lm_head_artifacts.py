"""LM head 基底アーティファクトの検査。全合格で終了コード0、1つでも不合格なら1。

使い方: $PY task/qwen/scripts/check_lm_head_artifacts.py [--artifacts-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_lm_head_artifacts import (  # noqa: E402
    BASES,
    CALIB_PATH,
    DIMS,
    HIDDEN_SIZE,
    MANIFEST_COPY,
    MODEL_REVISION,
    SUBFILES,
    VOCAB_SIZE,
    default_art_dir,
    excluded_files,
    load_prompts,
    overlap_problems,
    sha256_file,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    args = ap.parse_args()
    art = (args.artifacts_dir or default_art_dir()).resolve()
    fails: list[str] = []

    def check(ok: bool, msg: str) -> None:
        print(("PASS " if ok else "FAIL ") + msg, flush=True)
        if not ok:
            fails.append(msg)

    print(f"artifacts dir: {art}")
    mpath = art / "manifest.json"
    check(mpath.is_file(), f"manifest exists: {mpath}")
    if not mpath.is_file():
        print("RESULT: FAIL (1 failure)")
        return 1
    m = json.loads(mpath.read_text(encoding="utf-8"))
    check(m.get("model_revision") == MODEL_REVISION, f"model_revision == {MODEL_REVISION}")
    check(m.get("vocab_size") == VOCAB_SIZE, f"vocab_size == {VOCAB_SIZE}")
    check(m.get("hidden_size") == HIDDEN_SIZE, f"hidden_size == {HIDDEN_SIZE}")
    check(m.get("dims") == list(DIMS), f"dims == {list(DIMS)}")
    check(m.get("bases") == list(BASES), f"bases == {list(BASES)}")

    need = [f"{b}.pt" for b in BASES] + [f"{b}/{n}.pt" for b in BASES for n in SUBFILES]
    files = m.get("files", {})
    missing = [f for f in need if f not in files]
    check(not missing, f"manifest lists all {len(need)} files (missing={missing})")
    for rel, entry in sorted(files.items()):
        p = art / rel
        if not p.is_file():
            check(False, f"file exists: {rel}")
            continue
        check(sha256_file(p) == entry.get("sha256") and p.stat().st_size == entry.get("bytes"),
              f"sha256/bytes match: {rel}")

    copy_ok = MANIFEST_COPY.is_file() and json.loads(MANIFEST_COPY.read_text(encoding="utf-8")) == m
    check(copy_ok, f"{MANIFEST_COPY.name} == manifest.json")

    calib = load_prompts(CALIB_PATH)
    check(sorted(m.get("calib_prompt_ids", [])) == sorted(calib),
          f"calib_prompt_ids match {CALIB_PATH.name} ({len(calib)} ids)")
    check(m.get("calib_prompts_sha256") == sha256_file(CALIB_PATH), "calib_prompts_sha256 matches")

    ex = excluded_files()
    problems = overlap_problems(calib, ex)
    for p in problems:
        print(f"  {p}")
    check(not problems, f"no id/text overlap with {[p.name for p in ex]}")

    print(f"RESULT: {'PASS' if not fails else f'FAIL ({len(fails)} failures)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
