import asyncio
import os
from pathlib import Path
import sys
from textwrap import dedent
import time
from unittest.mock import AsyncMock, Mock

import pytest

from shinka.core import async_runner
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.core.billing import program_db_costs
from shinka.core.config import EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import JobScheduler, LocalJobConfig, SlurmCondaJobConfig, SlurmDockerJobConfig
from shinka.launch import scheduler as scheduler_module


SEED = "x = 1\n"
CANDIDATE = "x = 2\n"
EVALUATOR = dedent("""\
    import os
    import sys
    from pathlib import Path

    results = Path(sys.argv[sys.argv.index("--results_dir") + 1])
    candidate = Path(sys.argv[sys.argv.index("--program_path") + 1])
    if os.environ.get("PRECHECK_ACTIVATED") == "yes":
        assert candidate.with_suffix(".checked").is_file()
    candidate.with_suffix(".evaluated").touch()
    results.mkdir(parents=True, exist_ok=True)
    (results / "correct.json").write_text('{"correct": true}')
    (results / "metrics.json").write_text('{"combined_score": 42}')
""")


@pytest.fixture
def make_runner(tmp_path, monkeypatch):
    monkeypatch.setattr(async_runner, "refresh_model_catalog", Mock())
    monkeypatch.setattr(async_runner, "write_run_pricing_snapshot", Mock())
    monkeypatch.setattr(async_runner, "_validate_evo_config_model_env_access", Mock())
    monkeypatch.setattr(async_runner, "AsyncLLMClient", Mock())
    task = tmp_path / "task"
    task.mkdir()
    evaluator = task / "evaluate.py"
    evaluator.write_text(EVALUATOR)
    seed = task / "initial.py"
    seed.write_text(SEED)
    results = tmp_path / "results"
    results.mkdir()

    # 結果側に同名のフックが残っていても実行しない。
    (results / "precheck.py").write_text("raise RuntimeError('Wrong precheck')")

    def create(hook, *, copied=False, activate_script=None):
        if hook is not None:
            (task / "precheck.py").write_text(dedent(hook))
        job = LocalJobConfig(
            eval_program_path=str(evaluator),
            python_executable=sys.executable,
            activate_script=activate_script,
            eval_verbose=False,
        )
        if copied:
            # CLI の設定上書きよりも --task-dir の元ファイルを優先する。
            job.eval_program_path = str(results / "evaluate.py")
        runner = ShinkaEvolveRunner(
            EvolutionConfig(
                results_dir=str(results),
                init_program_path=str(seed),
                num_generations=2,
                llm_dynamic_selection=None,
                embedding_model=None,
            ),
            job,
            DatabaseConfig(num_islands=1),
            max_evaluation_jobs=1,
            max_proposal_jobs=1,
            max_db_workers=1,
            verbose=False,
            evaluate_str=EVALUATOR if copied else None,
            evaluation_source_path=evaluator if copied else None,
        )
        runner._run_patch_async = AsyncMock(return_value=("diff", {"api_costs": 0.25}, True))
        runner._run_fix_patch_async = runner._run_patch_async
        return runner

    return create, results


async def close_runner(runner):
    if runner.async_db is not None:
        await runner.async_db.close_async()
    if runner.db is not None:
        runner.db.close()
    runner.scheduler.shutdown()


async def submit_candidate(runner, results, monkeypatch):
    candidate = results / "gen_1" / "main.py"
    candidate.parent.mkdir()
    candidate.write_text(CANDIDATE)
    original = runner.scheduler.run_precheck

    async def check_in_slot(*args):
        assert runner.evaluation_slot_pool.in_use == 1
        assert runner.sampling_slot_pool.in_use == 0
        return await original(*args)

    monkeypatch.setattr(runner.scheduler, "run_precheck", check_in_slot)
    sampling_slot = await runner.sampling_slot_pool.acquire()
    return await runner._generate_evolved_proposal(
        1, "proposal-1", str(candidate), str(candidate.parent / "results"),
        None, None, None, time.time(), sampling_slot, 1,
    )


def test_precheck_absent_ignores_results_copy(make_runner, monkeypatch):
    create, results = make_runner
    runner = create(None, copied=True)
    precheck = AsyncMock(side_effect=AssertionError("Unexpected precheck"))
    monkeypatch.setattr(runner.scheduler, "run_precheck", precheck)

    async def run():
        try:
            await runner._setup_async()
            job = await submit_candidate(runner, results, monkeypatch)
            assert job is not None
            await runner.scheduler.get_job_results_async(job.job_id, job.results_dir)
            (seed,) = runner.db.get_all_programs()
            assert seed.correct and seed.combined_score == 42
            assert (results / "gen_0" / "main.evaluated").exists()
            assert (results / "gen_1" / "main.evaluated").exists()
            precheck.assert_not_awaited()
        finally:
            await close_runner(runner)

    asyncio.run(run())


def test_precheck_passes_seed_and_candidate_in_evaluator_environment(make_runner, monkeypatch):
    create, results = make_runner
    hook = """\
        import os
        from pathlib import Path
        import sys

        candidate = Path(sys.argv[1])
        assert candidate.is_absolute() and candidate.is_file()
        assert len(sys.argv) == 2
        assert os.environ["PRECHECK_ACTIVATED"] == "yes"
        assert os.environ["SHINKA_EVAL_VERBOSE"] == "0"
        candidate.with_suffix(".checked").touch()
    """
    activate = results / "activate env.sh"
    activate.write_text(
        f'export PATH="{Path(sys.executable).parent}:$PATH"\n'
        "export PRECHECK_ACTIVATED=yes\n"
    )
    runner = create(hook, copied=True, activate_script=str(activate))

    async def run():
        try:
            await runner._setup_async()
            job = await submit_candidate(runner, results, monkeypatch)
            assert job is not None
            await runner.scheduler.get_job_results_async(job.job_id, job.results_dir)
            for generation in (0, 1):
                directory = results / f"gen_{generation}"
                assert (directory / "main.checked").exists()
                assert (directory / "main.evaluated").exists()
                log = (results / "evolution_run.log").read_text()
                assert f"Precheck gen {generation}: {directory / 'main.py'} passed (" in log
        finally:
            await close_runner(runner)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        ("print('wrong stream'); print('prefix' + '界' * 302 + ' ' * 9000, file=sys.stderr); sys.exit(7)",
         "界" * 300),
        ("print('from stdout'); print(' ', file=sys.stderr); sys.exit(7)",
         "from stdout"),
        ("sys.exit(7)", "Exited with code 7"),
    ],
)
def test_precheck_rejects_candidate_once(make_runner, monkeypatch, body, reason):
    create, results = make_runner
    runner = create(
        "import sys\nfrom pathlib import Path\n"
        "if Path(sys.argv[1]).parent.name != 'gen_0':\n"
        f"    {body}\n"
    )
    submit = AsyncMock(side_effect=AssertionError("Rejected candidate submitted"))
    monkeypatch.setattr(runner.scheduler, "submit_async_nonblocking", submit)

    async def run():
        try:
            await runner._setup_async()
            assert await submit_candidate(runner, results, monkeypatch) is None
            submit.assert_not_awaited()
            assert runner.evaluation_slot_pool.in_use == runner.sampling_slot_pool.in_use == 0
            assert runner.completed_generations == 2
            assert runner.total_api_cost == pytest.approx(0.25)
            assert program_db_costs(runner.db.conn).total == pytest.approx(0.25)
            seed, rejected = sorted(runner.db.get_all_programs(), key=lambda p: p.generation)
            assert seed.correct and rejected.generation == 1
            assert not rejected.correct and rejected.combined_score == 0
            assert rejected.metadata["failure_stage"] == "precheck"
            assert rejected.metadata["failure_reason"] == f"precheck: {reason}"
            assert rejected.metadata["downstream_eval_submitted"] is False
            assert not (results / "gen_1" / "main.evaluated").exists()
            assert "main.py rejected (" in (results / "evolution_run.log").read_text()
        finally:
            await close_runner(runner)

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [False, True])
def test_precheck_rejects_seed_without_running_evaluator(make_runner, monkeypatch, timeout):
    create, results = make_runner
    reason = "Timed out after 0.25 seconds" if timeout else "seed rejected"
    hook = "import time; time.sleep(60)" if timeout else "raise SystemExit('seed rejected')"
    runner = create(hook)
    if timeout:
        monkeypatch.setattr(scheduler_module, "PRECHECK_TIMEOUT_SECONDS", 0.25)
    evaluate = Mock(side_effect=AssertionError("Rejected seed evaluated"))
    monkeypatch.setattr(runner.scheduler, "run", evaluate)

    async def run():
        try:
            await runner._setup_async()
            evaluate.assert_not_called()
            (seed,) = runner.db.get_all_programs()
            assert seed.generation == 0 and runner.completed_generations == 1
            assert not seed.correct and seed.combined_score == 0
            assert seed.metadata["failure_stage"] == "precheck"
            assert seed.metadata["failure_reason"] == f"precheck: {reason}"
            assert not (results / "gen_0" / "main.evaluated").exists()
        finally:
            await close_runner(runner)

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_precheck_timeout_and_cancellation_reap_process(tmp_path, monkeypatch, cancel):
    hook = tmp_path / "precheck.py"
    candidate = tmp_path / "main.py"
    hook.write_text(dedent("""\
        import os
        from pathlib import Path
        import sys
        import time

        Path(sys.argv[1]).write_text(str(os.getpid()))
        print("precheck still running", file=sys.stderr, flush=True)
        time.sleep(60)
    """))
    if not cancel:
        monkeypatch.setattr(scheduler_module, "PRECHECK_TIMEOUT_SECONDS", 1)
    scheduler = JobScheduler("local", LocalJobConfig())

    async def run():
        task = asyncio.create_task(scheduler.run_precheck(hook, candidate))
        try:
            async def wait_for_pid():
                while not candidate.exists() or not candidate.stat().st_size:
                    await asyncio.sleep(0.01)

            await asyncio.wait_for(wait_for_pid(), 5)
            pid = int(candidate.read_text())
            if cancel:
                task.cancel()
                await asyncio.sleep(0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert await task == "precheck still running"
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            scheduler.shutdown()

    asyncio.run(run())


def test_precheck_shares_local_conda_configuration(tmp_path, monkeypatch):
    hook = tmp_path / "precheck.py"
    candidate = tmp_path / "main.py"
    hook.write_text("import os; assert os.environ['OMP_NUM_THREADS'] == '3'\n")
    conda = tmp_path / "conda"
    conda.write_text(
        "#!/bin/sh\n"
        '[ "$1 $2 $3 $4 $5" = "run -n qwen --no-capture-output python" ] || exit 42\n'
        "shift 5\n"
        f'exec "{sys.executable}" "$@"\n'
    )
    conda.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    scheduler = JobScheduler(
        "local", LocalJobConfig(conda_env="qwen", numeric_threads_per_job=3)
    )
    try:
        assert asyncio.run(scheduler.run_precheck(hook, candidate)) is None
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("job_type", "config", "launcher", "prefix"),
    [
        ("slurm_conda", SlurmCondaJobConfig(conda_env="qwen"), "submit_slurm_conda", None),
        ("slurm_docker", SlurmDockerJobConfig(image="qwen"), "submit_slurm_docker", "/workspace"),
    ],
)
def test_precheck_slurm_uses_existing_launcher(
    tmp_path, monkeypatch, job_type, config, launcher, prefix
):
    monkeypatch.chdir(tmp_path)
    hook = tmp_path / "task" / "precheck.py"
    candidate = tmp_path / "main.py"
    scheduler = JobScheduler(job_type, config)
    submit = Mock(return_value="123")
    monkeypatch.setattr(scheduler_module, launcher, submit)
    monkeypatch.setattr(scheduler_module, "_read_controller", Mock(return_value=("COMPLETED", "0:0", 0)))

    try:
        assert asyncio.run(scheduler.run_precheck(hook, candidate)) is None
        args, kwargs = submit.call_args
        expected_paths = [str(hook), str(candidate)]
        if prefix is not None:
            expected_paths = [str(Path(prefix) / path.relative_to(tmp_path)) for path in (hook, candidate)]
        assert args[1] == ["python", *expected_paths]
        assert args[2] == "00:02:00"
        assert args[7 if prefix is None else 8] == "qwen"
        assert kwargs["eval_env"] == scheduler._build_eval_env()
        assert kwargs["strict_setup"] is True
    finally:
        scheduler.shutdown()


def test_precheck_slurm_failed_exit_uses_hook_logs(tmp_path, monkeypatch):
    hook = tmp_path / "precheck.py"
    candidate = tmp_path / "main.py"
    scheduler = JobScheduler("slurm_conda", SlurmCondaJobConfig(conda_env="qwen"))

    def submit(log_dir, *_args, **_kwargs):
        directory = Path(log_dir)
        (directory / "job_log.out").write_text("Activating conda environment")
        (directory / "precheck_log.out").write_text("")
        (directory / "precheck_log.err").write_text("")
        return "123"

    monkeypatch.setattr(scheduler_module, "submit_slurm_conda", submit)
    monkeypatch.setattr(
        scheduler_module, "_read_controller", Mock(return_value=("FAILED", "7:0", 0))
    )
    try:
        assert asyncio.run(scheduler.run_precheck(hook, candidate)) == (
            "Slurm precheck ended with state FAILED, exit code 7:0"
        )
    finally:
        scheduler.shutdown()


def test_precheck_slurm_rejects_unmapped_docker_path(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    scheduler = JobScheduler("slurm_docker", SlurmDockerJobConfig())
    submit = Mock()
    monkeypatch.setattr(scheduler_module, "submit_slurm_docker", submit)
    try:
        with pytest.raises(RuntimeError, match="Slurm Docker workspace"):
            asyncio.run(
                scheduler.run_precheck(tmp_path / "precheck.py", workspace / "main.py")
            )
        submit.assert_not_called()
    finally:
        scheduler.shutdown()
