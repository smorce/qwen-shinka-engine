"""Unified diff のトークン集合と Jaccard 類似度。"""

import ast
import difflib
import re
from collections.abc import Set

_HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:[ \t]+(.*))?")
_TOKEN = re.compile(r"\w+")
_DEF = re.compile(r"^(?:async\s+)?def\s+")
_NO_NEWLINE = "\\ No newline at end of file"


def diff_tokens(patch_text: str) -> set[str]:
    """各ハンクの追加・削除行とヘッダーの関数名からトークンを抽出する。"""
    tokens: set[str] = set()
    old_remaining = new_remaining = 0
    for line in patch_text.split("\n"):
        line = line.removesuffix("\r")
        if not (old_remaining or new_remaining):
            match = _HUNK.fullmatch(line)
            if match is None:
                continue
            _, old_count, _, new_count, heading = match.groups()
            old_remaining = int(old_count) if old_count is not None else 1
            new_remaining = int(new_count) if new_count is not None else 1
            if heading:
                names = _DEF.sub("", heading.strip()).partition("(")[0].rstrip()
                if all(name.isidentifier() for name in names.split(", ")):
                    tokens.update(_TOKEN.findall(names))
            continue

        # ハンク範囲内では --- や +++ で始まる行も差分本文になり得る。
        marker = line[:1]
        if marker == "-" and old_remaining:
            old_remaining -= 1
            tokens.update(_TOKEN.findall(line[1:]))
        elif marker == "+" and new_remaining:
            new_remaining -= 1
            tokens.update(_TOKEN.findall(line[1:]))
        elif marker == " " and old_remaining and new_remaining:
            old_remaining -= 1
            new_remaining -= 1
        elif line != _NO_NEWLINE:
            old_remaining = new_remaining = 0
    return tokens


def jaccard(left: Set[str], right: Set[str]) -> float:
    """積集合の要素数を和集合の要素数で割る。"""
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _function_ranges(source: str) -> list[tuple[int, int, str]]:
    ranges = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min(
                (decorator.lineno for decorator in node.decorator_list),
                default=node.lineno,
            )
            ranges.append((start, node.end_lineno, node.name))
    # 入れ子の関数では、変更行を含む最も内側の関数を使う。
    return sorted(ranges, key=lambda entry: (entry[1] - entry[0], -entry[0]))


def unified_diff(original: str, modified: str) -> str:
    """Python ソースの unified diff を生成し、変更を含む関数名を付ける。"""
    original = original.replace("\r\n", "\n").replace("\r", "\n")
    modified = modified.replace("\r\n", "\n").replace("\r", "\n")
    try:
        old_functions = _function_ranges(original)
        new_functions = _function_ranges(modified)
    except (SyntaxError, ValueError, RecursionError):
        old_functions = new_functions = []

    def lines(source: str) -> list[str]:
        parts = source.split("\n")
        return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])

    patch: list[str] = []
    headings: dict[int, set[str]] = {}
    names = None
    old_line = new_line = 0
    for line in difflib.unified_diff(
        lines(original), lines(modified), fromfile="original.py", tofile="main.py"
    ):
        if match := _HUNK.fullmatch(line.removesuffix("\n")):
            names = headings[len(patch)] = set()
            old_line, new_line = int(match[1]), int(match[3])
        elif names is not None:
            marker = line[0]
            if marker in ("-", "+"):
                line_number, functions = (
                    (old_line, old_functions)
                    if marker == "-"
                    else (new_line, new_functions)
                )
                for start, end, name in functions:
                    if start <= line_number <= end:
                        names.add(name)
                        break
            old_line += marker != "+"
            new_line += marker != "-"

        patch.append(line)
        if not line.endswith("\n"):
            patch[-1] += "\n"
            patch.append(_NO_NEWLINE + "\n")

    for index, names in headings.items():
        if names:
            patch[index] = (
                patch[index].removesuffix("\n") + " " + ", ".join(sorted(names)) + "\n"
            )
    return "".join(patch)
