"""変異生成の前に各 CLI の契約・利用枠・追加課金の状態を照合する。"""

from datetime import datetime, timezone
from decimal import Decimal
import fcntl
import json
import os
from pathlib import Path
import pty
import re
import select
import struct
import subprocess
import sys
import tempfile
import termios
import time

from websockets.sync.client import unix_connect


def check_codex(binary, evidence):
    # 変異生成と同じ認証設定を使い、照会用 CLI の stdin も閉じる。
    with tempfile.TemporaryDirectory(prefix="qwen-codex-") as directory:
        socket = Path(directory) / "rpc.sock"
        command = [
            binary, "app-server", "--listen", f"unix://{socket}",
            "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
        ]
        with subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            try:
                deadline = time.monotonic() + 5
                while not socket.is_socket():
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Codex account socket did not become available.")
                    time.sleep(0.1)
                with unix_connect(str(socket), open_timeout=5, close_timeout=1) as connection:
                    def request(identifier, method, params):
                        connection.send(json.dumps({
                            "id": identifier, "method": method, "params": params,
                        }))
                        deadline = time.monotonic() + 12
                        while time.monotonic() < deadline:
                            message = json.loads(connection.recv(timeout=deadline - time.monotonic()))
                            if message.get("id") == identifier:
                                if "result" in message:
                                    return message["result"]
                                raise RuntimeError(f"Codex RPC failed: {method}.")
                        raise TimeoutError(f"Codex RPC timed out: {method}.")

                    request(0, "initialize", {"clientInfo": {"name": "qwen-smoke", "version": "1"}})
                    connection.send(json.dumps({"method": "initialized"}))
                    account = request(1, "account/read", {}).get("account") or {}
                    result = request(2, "account/rateLimits/read", {})
            finally:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
    limits = result.get("rateLimits") or {}
    credits = limits.get("credits") or {}
    evidence.update(
        auth=account.get("type"), plan=account.get("planType"),
        quota_plan=limits.get("planType"), ordinary_usage_allowed=result.get("ordinaryUsageAllowed"),
        credits={name: credits.get(name) for name in ("hasCredits", "unlimited", "balance")},
        windows={name: limits.get(name) for name in ("primary", "secondary")},
    )
    if (
        evidence["auth"] != "chatgpt" or evidence["plan"] != "plus"
        or evidence["quota_plan"] != "plus" or credits.get("hasCredits") is not False
        or credits.get("unlimited") is not False or Decimal(credits["balance"]) != 0
    ):
        raise RuntimeError("Codex Plus with zero additional credits could not be confirmed.")
    if evidence["ordinary_usage_allowed"] is not True or limits.get("rateLimitReachedType"):
        raise RuntimeError("Codex included usage is unavailable.")


def read_claude_usage(binary):
    # /usage は対話専用。空の一時ディレクトリで端末を開き、組み込みコマンドだけを使う。
    with tempfile.TemporaryDirectory(prefix="qwen-claude-") as directory:
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 45, 180, 0, 0))
        try:
            process = subprocess.Popen(
                [binary, "--setting-sources", "", "--strict-mcp-config", "--permission-mode", "plan"],
                cwd=directory, env={**os.environ, "TERM": "xterm-256color", "NO_COLOR": "1"},
                stdin=slave, stdout=slave, stderr=slave,
            )
        except Exception:
            os.close(master)
            raise
        finally:
            os.close(slave)

        def read_until(pattern, seconds, phase):
            console = bytearray()
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                if not select.select([master], [], [], max(0, deadline - time.monotonic()))[0]:
                    break
                chunk = os.read(master, 65536)
                if not chunk:
                    break
                console.extend(chunk)
                screen = re.sub(
                    r"\x1b\[[0-9;?<>]*[ -/]*[A-Za-z~]",
                    lambda match: " " if match[0].endswith("G") else "",
                    console.decode(errors="replace"),
                )
                if re.search(pattern, screen):
                    return screen
            raise RuntimeError(f"Claude Code could not confirm {phase} for /usage.")

        try:
            start = read_until(r"Enter to confirm|plan mode on", 12, "startup")
            if "Yes, I trust this folder" in start:
                time.sleep(0.5)
                os.write(master, b"\x1b[B\r")
                read_until(r'plan mode on|Try "', 12, "the prompt")
            time.sleep(0.4)
            # 入力補完で組み込みの /usage を確認できた場合だけ実行する。
            for key in b"/usage":
                os.write(master, bytes([key]))
                time.sleep(0.12)
            read_until(r"ession cost, plan usag", 5, "the built-in command suggestion")
            os.write(master, b"\r")
            screen = read_until(
                r"Usage credits are off · /usage-credits to turn them on|"
                r"Usage credits are on|Failed to fetch usage",
                18, "the usage credits status",
            )
        finally:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            os.close(master)
    return [
        fragment.strip() for fragment in screen.splitlines()
        if re.search(r"Usage credits are |Estimated cost:|Total duration \(API\):|\b[0-9]+% used\b", fragment)
    ]


def check_claude(binary, evidence):
    auth = json.loads(subprocess.check_output(
        [binary, "--setting-sources", "", "auth", "status", "--json"],
        stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
    ))
    expected = {
        "loggedIn": True, "authMethod": "claude.ai",
        "apiProvider": "firstParty", "subscriptionType": "pro",
    }
    evidence.update((field, auth.get(field)) for field in expected)
    if any(evidence[field] != value for field, value in expected.items()):
        raise RuntimeError("Claude Pro first-party subscription authentication could not be confirmed.")
    evidence["usage_screen"] = read_claude_usage(binary)
    if not any(
        line == "Usage credits are off · /usage-credits to turn them on"
        for line in evidence["usage_screen"]
    ):
        raise RuntimeError("Claude usage credits are not confirmed off.")


def check_antigravity(binary, evidence):
    usage = json.loads(subprocess.check_output(
        [binary, "usage", "--json"], stdin=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, timeout=25,
    ))
    evidence["usage"] = usage
    config = Path.home() / ".gemini/antigravity-cli"
    state = json.loads((config / "cache/acp-auth-state.json").read_text())
    settings = json.loads((config / "settings.json").read_text())
    # CLI リファレンスで useG1Credits の既定値は false と定義されている。
    evidence.update(
        auth=state.get("methodId"), useG1Credits=settings.get("useG1Credits", False),
        credit_setting_source="settings.json" if "useG1Credits" in settings else "CLI default",
    )
    command = usage.get("command") or {}
    groups = (command.get("data") or {}).get("groups") or []
    buckets = [bucket for group in groups for bucket in group.get("buckets", [])]
    if usage.get("status") != "SUCCESS" or command.get("name") != "usage" or not buckets:
        raise RuntimeError("Antigravity individual quota could not be read.")
    if evidence["auth"] != "oauth-personal" or evidence["useG1Credits"] is not False:
        raise RuntimeError("Antigravity personal login and disabled AI credit overages could not be confirmed.")
    if any(
        type(bucket.get("remaining_fraction")) not in (int, float)
        or not 0 < bucket["remaining_fraction"] <= 1 for bucket in buckets
    ):
        raise RuntimeError("Antigravity included quota is unavailable.")


def main():
    output, codex, claude, antigravity = sys.argv[1:]
    report = {"checked_at": datetime.now(timezone.utc).isoformat(), "providers": {}}
    checks = (
        ("codex", check_codex, codex),
        ("claude", check_claude, claude),
        ("antigravity", check_antigravity, antigravity),
    )
    for name, check, binary in checks:
        evidence = report["providers"][name] = {}
        try:
            check(binary, evidence)
        except Exception as error:
            evidence["ok"] = False
            evidence["error"] = str(error)
        else:
            evidence["ok"] = True
    report["ok"] = all(provider["ok"] for provider in report["providers"].values())
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (Path(output) / "billing_preflight.json").write_text(result + "\n")
    print(result, flush=True)
    if not report["ok"]:
        sys.exit("Billing or included usage could not be verified. Mutation generation was not started.")


if __name__ == "__main__":
    main()
