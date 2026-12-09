import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shinka.core import async_runner
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.database.async_dbase import AsyncProgramDatabase
from shinka.llm.providers.result import QueryResult


BASE_TIME = datetime(2025, 1, 1, tzinfo=timezone.utc)
HEADING = "\n\n## Recent failures to avoid\n"
SYSTEM_PROMPTS = {"patch": "Sampled mutation prompt", "fix": "Sampled repair prompt"}


@pytest.fixture
def runner(tmp_path, monkeypatch):
    runner = object.__new__(ShinkaEvolveRunner)
    runner.results_dir = tmp_path
    db = ProgramDatabase(
        DatabaseConfig(db_path=str(tmp_path / "programs.sqlite"), num_islands=1),
        embedding_model="",
    )
    runner.async_db = AsyncProgramDatabase(db)
    runner.verbose = False
    runner.llm_selection = None
    runner.lang_ext = "py"
    runner.evo_config = SimpleNamespace(max_patch_attempts=1, language="python")
    runner._get_current_system_prompt = lambda: ("Evolved task prompt", "evolved")
    runner.prompt_sampler = SimpleNamespace(
        task_sys_msg="Shared task prompt",
        sample=lambda **_: (SYSTEM_PROMPTS["patch"], "Mutation request", "diff"),
        sample_fix=lambda **_: (SYSTEM_PROMPTS["fix"], "Repair request", "full"),
    )
    runner.llm = SimpleNamespace(
        get_kwargs=lambda **_: {"model_name": "test-model"},
        query=AsyncMock(return_value=_reply()),
    )
    monkeypatch.setattr(
        async_runner,
        "apply_patch_async",
        AsyncMock(return_value=("x = 2", 1, None, None, "patch", None)),
    )
    try:
        yield runner
    finally:
        asyncio.run(runner.async_db.close_async())
        db.close()


def _reply(content="Saved model response"):
    return QueryResult(
        content=content,
        msg="Request",
        system_msg="System prompt",
        new_msg_history=[],
        model_name="test-model",
        kwargs={},
        input_tokens=1,
        output_tokens=1,
    )


def _attempt(runner, generation, seconds, error, patch=1, *, success=False, response=True):
    path = runner.results_dir / f"gen_{generation}/attempts/novelty_1/resample_1/patch_{patch}"
    path.mkdir(parents=True)
    timestamp = BASE_TIME + timedelta(seconds=seconds)
    (path / "metadata.json").write_text(
        json.dumps({"success": success, "error_msg": error, "timestamp": timestamp.isoformat()}),
        encoding="utf-8",
    )
    if response:
        (path / "llm_response.txt").write_text("Model response", encoding="utf-8")
    return path


def _row(runner, generation, seconds, feedback="", *, correct=False, **metadata):
    runner.async_db.sync_db.conn.execute(
        """
        INSERT INTO programs (id, code, language, generation, timestamp, correct,
                              text_feedback, metadata)
        VALUES (lower(hex(randomblob(16))), 'x = 1', 'python', ?, ?, ?, ?, ?)
        """,
        (
            generation,
            (BASE_TIME + timedelta(seconds=seconds)).timestamp(),
            correct,
            feedback,
            json.dumps(metadata),
        ),
    )
    runner.async_db.sync_db.conn.commit()


async def _query_prompt(runner, mode, generation=100):
    program = Program(id="parent", code="x = 1", generation=0)
    if mode == "patch":
        result = await runner._run_patch_async(program, [], [], generation=generation)
    else:
        result = await runner._run_fix_patch_async(program, [], generation=generation)
    assert result[2] is True
    assert runner.prompt_sampler.task_sys_msg == "Shared task prompt"
    return runner.llm.query.call_args.kwargs["system_msg"]


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_saved_failures_reach_the_sampled_system_prompt(runner, mode):
    _attempt(runner, 5, 10, "SEARCH text not found\n\t in editable regions")
    _attempt(runner, 5, 13, "Successful retry", patch=2, success=True)
    _row(runner, 5, 14, "Successful evaluation", correct=True)
    _row(runner, 6, 20, "Wrong result\n on inputs")
    _row(
        runner, 7, 30, "Duplicate row for the same patch",
        failure_class="patch_apply_failed",
        failure_stage="proposal_generation",
        novelty_attempt=1, resample_attempt=1, patch_attempt=1,
    )
    _attempt(runner, 7, 12, "No changes applied")
    _row(
        runner, 8, 25, "Precheck row feedback",
        failure_stage="precheck", failure_reason="Rejected\t by precheck",
        results_missing=True, safe_processing=False,
    )
    _row(
        runner, 9, 22, "Evaluator feedback",
        stderr_log="Raw stderr\nIncorrect program: metrics.json is not a JSON object.",
    )

    assert asyncio.run(_query_prompt(runner, mode)) == (
        SYSTEM_PROMPTS[mode] + HEADING
        + "- Rejected by precheck\n"
        + "- Evaluator feedback Incorrect program: metrics.json is not a JSON object.\n"
        + "- Wrong result on inputs\n"
        + "- No changes applied\n"
        + "- SEARCH text not found in editable regions"
    )


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_empty_or_excluded_history_leaves_system_prompt_unchanged(runner, mode):
    assert asyncio.run(_query_prompt(runner, mode, generation=99)) == SYSTEM_PROMPTS[mode]

    _row(runner, 1, 1, "Success", correct=True)
    _row(runner, 2, 2, "\n\t ")
    _row(runner, 3, 3, "Copy", _is_island_copy=True)
    _row(runner, 4, 4, "Spawn", _spawned_island=True)
    _row(runner, 5, 5, "Too similar", failure_stage="novelty")
    _row(runner, 6, 6, "Connection failed", failure_class="llm_endpoint_error")
    _row(runner, 7, 7, "Unclassified failure", results_missing=True)
    _attempt(runner, 8, 8, "LLM response content was None.", response=False)
    _attempt(runner, 9, 9, "Could not extract code from patch string")
    _attempt(runner, 10, 10, "Successful response", success=True)
    partial = _attempt(runner, 11, 11, "Incomplete metadata")
    (partial / "metadata.json").write_text('{"success": false,', encoding="utf-8")
    _attempt(runner, 12, 12, "Late response", response=False)

    assert asyncio.run(_query_prompt(runner, mode)) == SYSTEM_PROMPTS[mode]


@pytest.mark.parametrize("mode", ["patch", "fix"])
def test_recent_feedback_is_bounded_and_ties_have_a_fixed_order(runner, mode):
    long_reason = " あ\n" * 300
    for generation in range(1, 5):
        _row(runner, generation, 1, f"Old result {generation}")
    _row(runner, 6, 10, "Earlier row" + long_reason)
    _row(runner, 6, 10, "Later row" + long_reason)
    _attempt(runner, 7, 10, "Apply exception in first attempt" + long_reason)
    _attempt(runner, 7, 10, "Apply exception in second attempt" + long_reason, patch=2)
    _row(runner, 8, 9, "Fallback patch error" + long_reason, failure_class="patch_apply_failed")
    _row(runner, 4, 11, "Newest timestamp" + long_reason)

    prompt = asyncio.run(_query_prompt(runner, mode))
    suffix = prompt.removeprefix(SYSTEM_PROMPTS[mode])
    assert suffix.startswith(HEADING)
    prefixes = [
        "Newest timestamp", "Apply exception in second attempt",
        "Apply exception in first attempt", "Later row", "Earlier row",
    ]
    expected = [
        "- " + " ".join((prefix + long_reason).split())[:200].rstrip()
        for prefix in prefixes
    ]
    assert suffix[len(HEADING):].splitlines() == expected
    assert len(suffix) <= 1200


def test_repair_reads_history_saved_after_the_previous_mutation(runner, monkeypatch):
    apply = AsyncMock(side_effect=[
        ("x = 1", 0, None, "No changes applied during mutation", None, None),
        ("x = 2", 1, None, None, "patch", None),
        ("x = 2", 1, None, None, "patch", None),
    ])
    monkeypatch.setattr(async_runner, "apply_patch_async", apply)
    runner.evo_config.max_patch_attempts = 2

    async def run():
        assert await _query_prompt(runner, "patch") == SYSTEM_PROMPTS["patch"]
        prompts = runner.llm.query.call_args_list
        assert prompts[1].kwargs["msg"] == (
            "The previous edit was not successful. Error: No changes applied during mutation"
            "\n\nTry again."
        )
        assert await _query_prompt(runner, "fix", generation=101) == (
            SYSTEM_PROMPTS["fix"] + HEADING + "- No changes applied during mutation"
        )

    asyncio.run(run())


def test_legacy_records_use_the_fields_still_available(runner):
    path = _attempt(runner, 1, 0, "No changes applied in legacy attempt") / "metadata.json"
    path.write_text(
        json.dumps({"success": False, "error_msg": "No changes applied in legacy attempt"}),
        encoding="utf-8",
    )
    saved_at = (BASE_TIME + timedelta(seconds=2)).timestamp()
    os.utime(path, (saved_at, saved_at))
    _row(runner, 2, 1, "Legacy evaluation feedback")
    _row(
        runner, 3, 3, "Generic proposal failure",
        node_kind="failed_proposal", last_error_msg="SEARCH text not found in legacy patch",
    )
    db = runner.async_db.sync_db
    db.conn.execute("UPDATE programs SET metadata = 'null' WHERE generation = 2")
    db.conn.commit()

    assert asyncio.run(_query_prompt(runner, "patch")) == (
        SYSTEM_PROMPTS["patch"] + HEADING
        + "- SEARCH text not found in legacy patch\n"
        + "- No changes applied in legacy attempt\n"
        + "- Legacy evaluation feedback"
    )
