import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shinka.core import async_runner
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.database.async_dbase import AsyncProgramDatabase
from shinka.llm.providers.result import QueryResult


HEADING = "\n\n## Recent successes to build on\n"
SYSTEM_PROMPTS = {"patch": "Sampled mutation prompt", "fix": "Sampled repair prompt"}


def _make_runner(path):
    runner = object.__new__(ShinkaEvolveRunner)
    runner.results_dir = path
    path.mkdir(parents=True, exist_ok=True)
    db = ProgramDatabase(
        DatabaseConfig(db_path=str(path / "programs.sqlite"), num_islands=1),
        embedding_model="",
    )
    runner.db = db
    runner.async_db = AsyncProgramDatabase(db)
    runner.verbose = False
    runner.llm_selection = None
    runner.lang_ext = "py"
    runner._diversity_threshold = None
    runner.evo_config = SimpleNamespace(max_patch_attempts=1, language="python")
    runner._get_current_system_prompt = lambda: (None, None)
    runner.prompt_sampler = SimpleNamespace(
        task_sys_msg="Shared task prompt",
        sample=lambda **_: (SYSTEM_PROMPTS["patch"], "Mutation request", "diff"),
        sample_fix=lambda **_: (SYSTEM_PROMPTS["fix"], "Repair request", "full"),
    )
    runner.llm = SimpleNamespace(
        get_kwargs=lambda **_: {"model_name": "test-model"},
        query=AsyncMock(return_value=QueryResult(
            content="Saved model response", msg="Request", system_msg="System",
            new_msg_history=[], model_name="test-model", kwargs={},
            input_tokens=1, output_tokens=1,
        )),
    )
    return runner, db


def _close(runner, db):
    asyncio.run(runner.async_db.close_async())
    db.close()


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(
        async_runner,
        "apply_patch_async",
        AsyncMock(return_value=("x = 2", 1, None, None, "patch", None)),
    )
    runner, db = _make_runner(tmp_path / "run")
    try:
        yield runner
    finally:
        _close(runner, db)


def _row(runner, id, generation, score, *, parent=None, correct=True, diff=None,
         metadata=None, commit=True):
    runner.db.conn.execute(
        """INSERT INTO programs (id, code, language, parent_id, generation, timestamp,
                                 code_diff, combined_score, correct, metadata)
           VALUES (?, 'x = 1', 'python', ?, ?, 0, ?, ?, ?, ?)""",
        (id, parent, generation, diff, score, correct,
         None if metadata is None else json.dumps(metadata)),
    )
    if commit:
        runner.db.conn.commit()


def _child(runner, id, generation, parent, score, description, **kwargs):
    metadata = kwargs.pop("metadata", {})
    metadata.setdefault("patch_description", description)
    _row(runner, id, generation, score, parent=parent, metadata=metadata, **kwargs)


async def _query_prompt(runner, mode, generation=10):
    program = Program(id="parent", code="x = 1", generation=0)
    if mode == "patch":
        result = await runner._run_patch_async(program, [], [], generation=generation)
    else:
        result = await runner._run_fix_patch_async(program, [], generation=generation)
    assert result[2] is True
    return runner.llm.query.call_args.kwargs["system_msg"]


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_committed_successes_reach_the_sent_prompt(runner, mode, tmp_path):
    _row(runner, "root", 0, 1.5)
    _row(runner, "copy", 0, 2.0, parent="root", metadata={"_is_island_copy": True})
    _child(runner, "a", 1, "root", 3.25, "  - Fuse\n the\tloops  ")
    _child(runner, "b", 2, "copy", 2.5, "", diff="--- a\n+++ b\n@@\n+\n-   x  =  1\n+x = 2")
    # 子が島コピー・多様性拒否・不正解・失敗・未評価・同点・悪化は対象外。
    _child(runner, "c", 3, "root", 9.0, "Copy", metadata={"_is_island_copy": True})
    _child(runner, "d", 3, "root", 9.0, "Spawn", metadata={"_spawned_island": True})
    _child(runner, "e", 3, "root", 9.0, "Similar", metadata={"diversity_rejected": True})
    _child(runner, "f", 3, "root", 9.0, "Incorrect", correct=False)
    _child(runner, "g", 3, "root", 9.0, "Failed", correct=False,
           metadata={"node_kind": "failed_proposal"})
    _child(runner, "h", 3, "root", None, "Unevaluated")
    _child(runner, "i", 3, "root", 1.5, "Tie")
    _child(runner, "j", 3, "root", 1.0, "Worse")
    # 親スコアが欠損・非有限、親が存在しない行も既定値で補わない。
    _row(runner, "noscore", 1, None, parent="root")
    _child(runner, "k", 3, "noscore", 9.0, "Missing parent score")
    _child(runner, "l", 3, "missing", 9.0, "Missing parent")
    _child(runner, "m", 3, "root", float("inf"), "Infinite")
    # 説明が使えない行と壊れた行は省く。
    _child(runner, "n", 3, "root", 9.0, " \n ", diff="--- a\n+++ b\n+ \n")
    _row(runner, "o", 3, 9.0, parent="root", metadata=None)
    runner.db.conn.execute(
        "INSERT INTO programs (id, code, language, parent_id, generation, timestamp,"
        " combined_score, correct, metadata) VALUES"
        " ('p', 'x', 'python', 'root', 3, 0, 'bad', 1, '{}'),"
        " ('q', 'x', 'python', 'root', 3, 0, 9.0, 1, '{broken'),"
        " ('r', 'x', 'python', 'root', 'three', 0, 9.0, 1, '{\"patch_description\": \"Bad gen\"}')"
    )
    runner.db.conn.commit()
    # 同世代・将来世代は対象外。
    _child(runner, "s", 10, "root", 9.0, "Same generation")
    _child(runner, "t", 11, "root", 9.0, "Future generation")
    # 未確定の行は読まない。
    _child(runner, "u", 4, "root", 9.0, "Uncommitted", commit=False)
    # 別ランの成功は混ざらない。
    other, other_db = _make_runner(tmp_path / "other")
    _row(other, "root", 0, 0.0)
    _child(other, "z", 1, "root", 100.0, "Other run")
    _close(other, other_db)

    prompt = asyncio.run(_query_prompt(runner, mode))
    runner.db.conn.rollback()
    assert prompt == (
        SYSTEM_PROMPTS[mode] + HEADING
        + "- Gen 1: 1.5 -> 3.25 | Fuse the loops\n"
        + "- Gen 2: 2.0 -> 2.5 | x = 1"
    )


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_empty_board_leaves_prompt_unchanged(runner, mode, tmp_path):
    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]
    _row(runner, "root", 0, 1.0)
    _child(runner, "a", 2, "root", 0.5, "Worse")
    assert asyncio.run(_query_prompt(runner, mode, generation=2)) == SYSTEM_PROMPTS[mode]
    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]

    runner.db.config = SimpleNamespace(db_path=str(tmp_path / "missing.sqlite"))
    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]
    assert not (tmp_path / "missing.sqlite").exists()
    runner.db = None
    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_sqlite_read_error_leaves_prompt_unchanged(runner, mode, monkeypatch):
    _row(runner, "root", 0, 1.0)
    _child(runner, "a", 1, "root", 2.0, "Better")

    def fail(*_):
        raise async_runner.sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(runner, "_read_diversity_rows", fail)
    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_board_is_ordered_and_bounded(runner, mode):
    long = "word " * 100
    _row(runner, "root", 0, 0.0)
    _child(runner, "small", 9, "root", 0.1, "Small")
    _child(runner, "b", 3, "root", 2.0, "Tie b " + long)
    _child(runner, "a", 3, "root", 2.0, "Tie a " + long)
    _child(runner, "newer", 4, "root", 2.0, "Newer tie")
    _child(runner, "best", 1, "root", 5.0, "Best")
    _child(runner, "mid", 2, "root", 1.0, "Mid")
    _child(runner, "low", 8, "root", 0.5, "Low")

    suffix = asyncio.run(_query_prompt(runner, mode)).removeprefix(SYSTEM_PROMPTS[mode])
    assert suffix.startswith(HEADING)
    lines = suffix[len(HEADING):].splitlines()
    assert lines[0] == "- Gen 1: 0.0 -> 5.0 | Best"
    assert lines[1] == "- Gen 4: 0.0 -> 2.0 | Newer tie"
    assert lines[2].startswith("- Gen 3: 0.0 -> 2.0 | Tie a word")
    assert lines[3].startswith("- Gen 3: 0.0 -> 2.0 | Tie b word")
    assert lines[4] == "- Gen 2: 0.0 -> 1.0 | Mid"
    assert len(lines) == 5
    assert all(len(line) <= 200 for line in lines)
    prefix = "- Gen 3: 0.0 -> 2.0 | "
    assert lines[2] == prefix + ("Tie a " + " ".join(long.split()))[: 200 - len(prefix)].rstrip()
