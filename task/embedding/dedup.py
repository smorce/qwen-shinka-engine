"""本プロジェクトで確定した二段階の重複候補判定（標準ライブラリのみ）。

仕様は task/EMBEDDING.md の「確定仕様: 二段階判定」を参照。

1. docstring を除いた Python 構文木が一致 → ``matching_structure``（コメント・docstring のみの変更候補）
2. 構文木が異なり、コサイン類似度が ``LOW_THRESHOLD`` 未満 → ``below_threshold``（名前変更の目視確認候補）
3. それ以外 → ``keep``。構文解析に失敗した組は ``parse_failed`` として保持する。

候補に挙がったこと自体でコードを除外しない（目視確認に回すだけ）。
Shinka 既定の ``cosine > 0.99`` による単一閾値判定は使わない。
"""

from __future__ import annotations

import ast
import math
from typing import Sequence

MODEL_ID = "nomic-ai/CodeRankEmbed"
MODEL_REVISION = "3c4b60807d71f79b43f3c4363786d9493691f8b1"
SHINKA_EMBEDDING_MODEL = f"local/{MODEL_ID}@http://localhost:18080/v1"
EMBEDDING_DIM = 768
LOW_THRESHOLD = 0.7880
CANDIDATE_REASONS = ("matching_structure", "below_threshold")


def structure_without_docstrings(source: str) -> str:
    """モジュール・クラス・関数先頭の docstring を除いた構文木のダンプを返す。"""
    tree = ast.parse(source, type_comments=True)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                del node.body[0]
    return ast.dump(tree, include_attributes=False)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb)


def judge(left: str, right: str, cosine_score: float, low_threshold: float = LOW_THRESHOLD) -> str:
    """二段階判定の理由コードを返す（``matching_structure`` / ``below_threshold`` / ``keep`` / ``parse_failed``）。"""
    try:
        if structure_without_docstrings(left) == structure_without_docstrings(right):
            return "matching_structure"
    except SyntaxError:
        return "parse_failed"
    return "below_threshold" if cosine_score < low_threshold else "keep"


def is_candidate(reason: str) -> bool:
    return reason in CANDIDATE_REASONS
