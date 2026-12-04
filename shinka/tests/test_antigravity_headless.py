from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from shinka.cli import models as cli_models
from shinka.llm.providers.headless import query_headless, query_headless_async
from shinka.model_availability import validate_model_env_access


@pytest.fixture
def fake_agy(tmp_path, monkeypatch):
    binary = tmp_path / "agy"
    binary.write_text(
        f"#!{sys.executable}\n"
        r"""
import json
import os
import subprocess
import sys
import time

args = sys.argv[1:]
scenario = os.environ.get("FAKE_AGY_SCENARIO", "normal")

def emit(**message):
    print(json.dumps({"jsonrpc": "2.0", **message}), flush=True)

if args == ["usage", "--json"]:
    if scenario == "usage_error":
        print("usage unavailable", file=sys.stderr)
        sys.exit(11)
    if scenario == "usage_error_json":
        print('{"status":"ERROR","error":"usage unavailable"}')
        sys.exit(0)
    print('{"status":"SUCCESS","response":"remaining quota"}')
    sys.exit(0)

if args[0] == "--input-format":
    assert args == [
        "--input-format", "stream-json", "--output-format", "stream-json",
        "--mode", "plan", "--disable-slash-commands",
    ]
    event = json.loads(sys.stdin.buffer.readline())
    assert event["event"] == "user"
    prompt = event["message"]["content"]
    assert "System instructions" in prompt
    assert "Previous messages" in prompt
    assert sys.stdin.buffer.read() == b""
    if scenario == "crash_long_prompt":
        with open("received-prompt.txt", "wb") as received:
            received.write(prompt.encode("utf-8"))
    print(json.dumps({"event": "init"}))
    print(json.dumps({"event": "step_update"}))
    print(json.dumps({
        "event": "result",
        "result": {"status": "SUCCESS", "response": "fallback", "usage": {"input_tokens": 5}},
    }))
    sys.exit(0)

assert args == ["acp", "--stdio"]
for line in sys.stdin:
    request = json.loads(line)
    assert request["jsonrpc"] == "2.0"
    method = request["method"]
    params = request["params"]
    if method == "initialize":
        if scenario == "initialize_error":
            emit(id=request["id"], error={"code": -32603, "message": "init failed"})
            continue
        assert params == {"protocolVersion": 1, "clientCapabilities": {}}
        result = {"protocolVersion": 1}
    elif method == "session/new":
        assert params == {"cwd": os.getcwd(), "mcpServers": []}
        result = {
            "sessionId": "test-session",
            "configOptions": [
                {"id": "model", "category": "model", "currentValue": "default"},
                {"id": "effort", "category": "thought_level", "currentValue": "high"},
            ],
        }
    elif method == "session/set_config_option":
        assert params["sessionId"] == "test-session"
        assert (params["configId"], params["value"]) in {
            ("model", "selected"), ("updated_effort", "low")
        }
        result = {"configOptions": [
            {"id": "updated_effort", "category": "thought_level", "currentValue": "medium"},
        ]}
    else:
        assert method == "session/prompt"
        assert params["sessionId"] == "test-session"
        assert params["prompt"][0]["type"] == "text"
        assert "System instructions" in params["prompt"][0]["text"]
        if scenario == "prompt_error":
            emit(id=request["id"], error={"code": -32603, "message": "prompt rejected"})
            continue
        if scenario in {
            "crash", "crash_child_stderr", "crash_child_pipes", "crash_long_prompt",
            "plan_crash", "plan_crash_child_pipes",
        }:
            if scenario in {"crash_child_stderr", "crash_child_pipes", "plan_crash_child_pipes"}:
                subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(120)"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL if scenario == "crash_child_stderr" else None,
                )
            if scenario in {"plan_crash", "plan_crash_child_pipes"}:
                emit(method="session/update", params={
                    "sessionId": "test-session",
                    "update": {
                        "sessionUpdate": "plan",
                        "entries": [{"content": "Generate a patch", "priority": "high", "status": "pending"}],
                    },
                })
            print("ACP crashed during the prompt", file=sys.stderr)
            sys.exit(17)
        if scenario == "clean_exit":
            sys.exit(0)
        if scenario == "prompt_timeout":
            time.sleep(120)
        if scenario == "prompt_timeout_eof":
            assert sys.stdin.readline() == ""
            sys.exit(19)
        for text in ("first", " second"):
            emit(method="session/update", params={
                "sessionId": "test-session",
                "update": {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": text},
                },
            })
        if scenario == "partial_crash":
            print("ACP crashed after a chunk", file=sys.stderr)
            sys.exit(18)
        result = {"stopReason": "end_turn", "usage": {"inputTokens": 7}}
    emit(id=request["id"], result=result)
""",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    monkeypatch.setenv("SHINKA_ANTIGRAVITY_BINARY", str(binary))
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", str(tmp_path / "unexpected-headless"))
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "5")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    return binary


def _query_args(tmp_path, model="headless/antigravity"):
    return dict(
        client=None,
        model=model,
        msg="User request",
        system_msg="System instructions",
        msg_history=[{"role": "user", "content": "Previous messages"}],
        output_model=None,
        headless_work_dir=str(tmp_path),
    )


def test_antigravity_acp_async(fake_agy, tmp_path):
    result = asyncio.run(
        query_headless_async(
            **_query_args(tmp_path, "headless/antigravity@selected?effort=low")
        )
    )
    assert result.content == "first second"
    assert result.input_tokens == 7
    assert result.kwargs["headless_route"] == "acp"
    assert result.kwargs["headless_acp_exit_code"] == 0


@pytest.mark.parametrize("scenario", ["crash", "crash_child_stderr", "crash_child_pipes"])
def test_antigravity_acp_crash_falls_back(
    fake_agy, tmp_path, monkeypatch, caplog, scenario
):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", scenario)
    result = query_headless(**_query_args(tmp_path))
    assert result.content == "fallback"
    assert result.input_tokens == 5
    assert result.kwargs["headless_route"] == "print_fallback"
    failure = result.kwargs["headless_fallback"]
    process_exit_reason = "session/prompt: ConnectionError: ACP process exited before the RPC response."
    if scenario == "crash_child_pipes":
        assert failure["reason"] == process_exit_reason
    else:
        assert failure["reason"] in {
            process_exit_reason,
            "session/prompt: ConnectionError: ACP stdout closed before the RPC response.",
        }
    assert failure["exit_code"] == 17
    assert failure["stderr"] == "ACP crashed during the prompt\n"
    assert "route=print_fallback" in caplog.text
    assert json.dumps(failure) in caplog.text


def test_antigravity_fallback_preserves_long_prompt(fake_agy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", "crash_long_prompt")
    args = _query_args(tmp_path)
    args["msg"] = "あ\n" * 37_500 + "末尾"
    result = query_headless(**args)

    assert result.kwargs["headless_route"] == "print_fallback"
    received = (tmp_path / "received-prompt.txt").read_bytes()
    expected = Path(result.kwargs["headless_prompt_path"]).read_bytes()
    assert len(expected) > 150_000
    assert received == expected


def test_antigravity_acp_init_error_falls_back(fake_agy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", "initialize_error")
    result = query_headless(**_query_args(tmp_path))
    assert result.kwargs["headless_route"] == "print_fallback"
    assert "init failed" in result.kwargs["headless_fallback"]["reason"]
    assert result.kwargs["headless_fallback"]["exit_code"] == 0


@pytest.mark.parametrize(
    "scenario, error",
    [
        ("prompt_error", "prompt rejected"),
        ("partial_crash", "ACP crashed after a chunk"),
        ("plan_crash", r'"exit_code": 17.*ACP crashed during the prompt'),
        ("plan_crash_child_pipes", r'"exit_code": 17.*ACP crashed during the prompt'),
        ("clean_exit", "ACP (stdout closed|process exited) before the RPC response"),
    ],
)
def test_antigravity_does_not_fall_back_after_response(
    fake_agy, tmp_path, monkeypatch, caplog, scenario, error
):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", scenario)
    with pytest.raises(RuntimeError, match=error):
        query_headless(**_query_args(tmp_path))
    assert "route=print_fallback" not in caplog.text


@pytest.mark.parametrize("scenario", ["prompt_timeout", "prompt_timeout_eof"])
def test_antigravity_prompt_timeout_stops_process_without_fallback(
    fake_agy, tmp_path, monkeypatch, caplog, scenario
):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", scenario)
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "1")
    with pytest.raises(TimeoutError, match="timed out"):
        query_headless(**_query_args(tmp_path))
    assert "route=print_fallback" not in caplog.text


def test_antigravity_check_uses_official_usage(fake_agy, capsys):
    validate_model_env_access(llm_models=["headless/antigravity"])
    assert cli_models.main(["--check", "headless/antigravity"]) == 0
    stdout, stderr = capsys.readouterr()
    assert f"$ {fake_agy} usage --json\n" in stdout
    assert '{"status":"SUCCESS","response":"remaining quota"}\n' in stdout
    assert "exit_code=0\n" in stdout
    assert not stderr


def test_antigravity_check_reports_usage_failure(fake_agy, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", "usage_error")
    assert cli_models.main(["--check", "headless/antigravity"]) == 1
    stdout, stderr = capsys.readouterr()
    assert "exit_code=11\n" in stdout
    assert "usage unavailable\n" in stderr
    assert "Headless availability check failed (exit code 11)" in stderr


def test_antigravity_check_rejects_error_status_with_zero_exit(fake_agy, monkeypatch):
    monkeypatch.setenv("FAKE_AGY_SCENARIO", "usage_error_json")
    with pytest.raises(ValueError, match="Antigravity usage failed"):
        validate_model_env_access(llm_models=["headless/antigravity"])
