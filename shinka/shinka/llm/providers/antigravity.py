from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import Coroutine
from contextlib import suppress
from pathlib import Path

from shinka.api_budget import check_provider_attempt

DEFAULT_ANTIGRAVITY_BINARY = "/home/smorce/.local/bin/agy"
ANTIGRAVITY_BINARY_ENV = "SHINKA_ANTIGRAVITY_BINARY"

logger = logging.getLogger(__name__)


def antigravity_binary() -> str:
    binary = os.getenv(ANTIGRAVITY_BINARY_ENV, DEFAULT_ANTIGRAVITY_BINARY)
    if not os.path.isabs(binary):
        raise ValueError(f"{ANTIGRAVITY_BINARY_ENV} must be an absolute path.")
    return binary


async def _spawn(command: list[str], cwd: Path) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
        limit=4 * 1024 * 1024,
    )


def _signal_group(process: asyncio.subprocess.Process, sig: signal.Signals) -> None:
    with suppress(ProcessLookupError):
        os.killpg(process.pid, sig)


async def _wait_for_acp_exit(process: asyncio.subprocess.Process) -> None:
    # wait() はパイプの切断も待つことがあるため、本体の終了コードを監視する。
    while process.returncode is None:
        await asyncio.sleep(0.05)


async def _run_acp_exchange(
    process: asyncio.subprocess.Process, exchange: Coroutine, timeout: float
) -> dict:
    exchange_task = asyncio.create_task(exchange)
    exit_task = asyncio.create_task(_wait_for_acp_exit(process))
    try:
        await asyncio.wait(
            (exchange_task, exit_task),
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if exchange_task.done():
            return exchange_task.result()
        if process.returncode is None:
            raise asyncio.TimeoutError

        # 本体は終了済み。パイプを保持する子を終了し、到着済みの応答を処理する。
        _signal_group(process, signal.SIGKILL)
        try:
            return await asyncio.wait_for(exchange_task, timeout=1)
        except (ConnectionError, asyncio.TimeoutError) as exc:
            raise ConnectionError("ACP process exited before the RPC response.") from exc
    finally:
        exchange_task.cancel()
        exit_task.cancel()
        await asyncio.gather(exchange_task, exit_task, return_exceptions=True)


async def _close_acp(
    process: asyncio.subprocess.Process, stderr_task: asyncio.Task[bytes]
) -> tuple[str, bool]:
    process.stdin.close()
    # 受信側を読み切り、終了処理中の書き込みで子プロセスが詰まるのを防ぐ。
    drain = asyncio.gather(process.stdout.read(), stderr_task, process.wait())
    acp_signalled = False
    try:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                await asyncio.wait_for(asyncio.shield(drain), timeout=1)
                break
            except asyncio.TimeoutError:
                # ACP 本体の終了後も、子プロセスがパイプを保持することがある。
                if process.returncode is None:
                    acp_signalled = True
                _signal_group(process, sig)
        _, stderr, _ = await asyncio.wait_for(asyncio.shield(drain), timeout=1)
        return stderr.decode("utf-8", errors="replace"), acp_signalled
    finally:
        if not drain.done():
            _signal_group(process, signal.SIGKILL)
            drain.cancel()
            with suppress(asyncio.CancelledError):
                await drain


class _ACPError(RuntimeError):
    pass


class _ACPConnection:
    def __init__(self, process: asyncio.subprocess.Process):
        self.process = process
        self.request_id = 0
        self.session_id: str | None = None
        self.chunks: list[str] = []
        self.prompt_responded = False

    async def send(self, message: dict) -> None:
        payload = json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False)
        self.process.stdin.write((payload + "\n").encode("utf-8"))
        await self.process.stdin.drain()

    async def request(self, method: str, params: dict) -> dict:
        self.request_id += 1
        request_id = self.request_id
        await self.send({"id": request_id, "method": method, "params": params})
        while True:
            line = await self.process.stdout.readline()
            if not line:
                raise ConnectionError("ACP stdout closed before the RPC response.")
            message = json.loads(line)
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
                raise _ACPError("Invalid ACP JSON-RPC message.")
            incoming_method = message.get("method")
            if incoming_method is not None:
                await self.handle_agent_message(
                    message, prompting=method == "session/prompt"
                )
                continue
            if message.get("id") != request_id:
                continue
            if method == "session/prompt":
                self.prompt_responded = True
            if "error" in message:
                raise _ACPError(
                    f"{method}: {json.dumps(message['error'], ensure_ascii=False)}"
                )
            result = message.get("result")
            if not isinstance(result, dict):
                raise _ACPError(f"{method} did not return an ACP result object.")
            return result

    async def handle_agent_message(self, message: dict, *, prompting: bool) -> None:
        method = message["method"]
        params = message.get("params") or {}
        if "id" in message:
            if method == "session/request_permission":
                reply = {"result": {"outcome": {"outcome": "cancelled"}}}
            else:
                reply = {"error": {"code": -32601, "message": "Method not supported"}}
            await self.send({"id": message["id"], **reply})
        elif (
            prompting
            and method == "session/update"
            and params.get("sessionId") == self.session_id
        ):
            update = params.get("update") or {}
            kind = update.get("sessionUpdate")
            if kind in {
                "agent_message_chunk",
                "agent_thought_chunk",
                "tool_call",
                "tool_call_update",
                "plan",
            }:
                self.prompt_responded = True
            if kind == "agent_message_chunk":
                content = update.get("content") or {}
                if content.get("type") == "text":
                    self.chunks.append(content["text"])

    async def configure(
        self, config_options: list[dict], category: str, value: str
    ) -> list[dict]:
        option = next(
            (item for item in config_options if item.get("category") == category),
            None,
        )
        if option is None:
            raise _ACPError(f"ACP session does not advertise the {category!r} option.")
        if option.get("currentValue") == value:
            return config_options
        result = await self.request(
            "session/set_config_option",
            {
                "sessionId": self.session_id,
                "configId": option["id"],
                "value": value,
            },
        )
        return result.get("configOptions", config_options)


async def _print_query(
    binary: str,
    cwd: Path,
    prompt: str,
    model: str | None,
    effort: str | None,
    timeout: float,
) -> tuple[str, dict]:
    command = [
        binary,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--mode",
        "plan",
        "--disable-slash-commands",
    ]
    if model:
        command.extend(["--model", model])
    if effort:
        command.extend(["--effort", effort])
    message = {"event": "user", "message": {"content": prompt}}
    stdin = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
    check_provider_attempt()
    process = await _spawn(command, cwd)
    output = asyncio.create_task(process.communicate(stdin))
    try:
        stdout, stderr = await asyncio.wait_for(asyncio.shield(output), timeout=timeout)
    finally:
        if not output.done():
            _signal_group(process, signal.SIGKILL)
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(output, timeout=2)
    if process.returncode != 0:
        detail = (stderr or stdout).decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Antigravity print failed (exit code {process.returncode}): {detail}"
        )
    for line in stdout.splitlines():
        event = json.loads(line)
        if event.get("event") == "result":
            payload = event["result"]
            break
    else:
        raise RuntimeError("Antigravity print did not return a result event.")
    if payload.get("status") != "SUCCESS":
        raise RuntimeError(
            f"Antigravity print failed: {payload.get('error') or payload}"
        )
    return payload["response"], payload.get("usage") or {}


async def run_antigravity(
    *, prompt_path: Path, model: str | None, effort: str | None, timeout: float
) -> tuple[str, dict, dict]:
    binary = antigravity_binary()
    cwd = prompt_path.parent.parent
    prompt = prompt_path.read_text(encoding="utf-8")
    command = [binary, "acp", "--stdio"]
    connection = None
    stage = "spawn"
    exit_code = None
    acp_signalled = False
    stderr = ""
    check_provider_attempt()
    try:
        process = await asyncio.wait_for(_spawn(command, cwd), timeout=timeout)
        connection = _ACPConnection(process)
        stderr_task = asyncio.create_task(process.stderr.read())

        async def exchange() -> dict:
            nonlocal stage
            stage = "initialize"
            init = await connection.request(
                "initialize", {"protocolVersion": 1, "clientCapabilities": {}}
            )
            if init.get("protocolVersion") != 1:
                raise _ACPError(
                    f"Unsupported ACP version: {init.get('protocolVersion')!r}"
                )
            stage = "session/new"
            session = await connection.request(
                "session/new", {"cwd": str(cwd), "mcpServers": []}
            )
            connection.session_id = session.get("sessionId")
            if not connection.session_id:
                raise _ACPError("ACP session/new did not return a session ID.")
            stage = "session configuration"
            options = session.get("configOptions") or []
            if model:
                options = await connection.configure(options, "model", model)
            if effort:
                await connection.configure(options, "thought_level", effort)
            stage = "session/prompt"
            result = await connection.request(
                "session/prompt",
                {
                    "sessionId": connection.session_id,
                    "prompt": [{"type": "text", "text": prompt}],
                },
            )
            if result.get("stopReason") != "end_turn":
                raise _ACPError(f"ACP prompt stopped: {result.get('stopReason')!r}")
            return result

        try:
            result = await _run_acp_exchange(process, exchange(), timeout)
        finally:
            stderr, acp_signalled = await _close_acp(process, stderr_task)
            exit_code = process.returncode
        if exit_code and not acp_signalled:
            raise _ACPError(
                "ACP process exited with an error after the prompt response."
            )
    except (OSError, asyncio.TimeoutError, ValueError, _ACPError) as exc:
        responded = connection is not None and connection.prompt_responded
        initialization_failed = stage in {"spawn", "initialize", "session/new"}
        crashed = (
            bool(exit_code)
            and not acp_signalled
            and not isinstance(exc, asyncio.TimeoutError)
        )
        eligible = not responded and (initialization_failed or crashed)
        detail = (
            f"timed out after {timeout:g}s"
            if isinstance(exc, asyncio.TimeoutError)
            else str(exc)
        )
        failure = {
            "reason": f"{stage}: {type(exc).__name__}: {detail}",
            "exit_code": exit_code,
            "stderr": stderr,
        }
        if not eligible:
            logger.error(
                "Antigravity route=acp command=%s failure=%s",
                command,
                json.dumps(failure),
            )
            if isinstance(exc, asyncio.TimeoutError):
                raise TimeoutError(
                    f"Antigravity ACP failed: {json.dumps(failure)}"
                ) from exc
            raise RuntimeError(
                f"Antigravity ACP failed: {json.dumps(failure)}"
            ) from exc
        logger.warning(
            "Antigravity route=print_fallback command=%s acp_failure=%s",
            command,
            json.dumps(failure),
        )
        content, usage = await _print_query(binary, cwd, prompt, model, effort, timeout)
        return (
            content.strip(),
            usage,
            {
                "headless_route": "print_fallback",
                "headless_fallback": failure,
            },
        )

    logger.info("Antigravity route=acp command=%s exit_code=%s", command, exit_code)
    usage = result.get("usage") or {}
    return (
        "".join(connection.chunks).strip(),
        usage,
        {
            "headless_route": "acp",
            "headless_acp_exit_code": exit_code,
        },
    )
