"""Run one Kaggle task with a local mini-SWE-agent or live-swe-agent model."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
IMAGE = "gemma-swe-sandbox:public"
GRADER_VERSION = "2026-09-25-dependency-era-v5"
MINI = ROOT / "benchmarks/vendor/mini-swe-agent"
LIVE = ROOT / "benchmarks/vendor/live-swe-agent"
NODE = ROOT / "benchmarks/cache/node/node-v22.23.3-linux-x64"
PI_PACKAGES = ROOT / "benchmarks/cache/npm/node_modules"
ENVIRONMENT_EXCLUSIONS = {
    "requests_6589": ["test_unicode_header_name", "test_https_warnings", "test_redirecting_to_bad_url"],
    "requests_6592": ["test_https_warnings", "test_redirecting_to_bad_url"],
    "requests_6629": ["test_https_warnings", "test_redirecting_to_bad_url"],
    "requests_6757": ["test_different_connection_pool_for_mtls_settings"],
    "rich_3472": ["test_attrs_broken_310"],
}


def command(args: list[str], *, cwd: Path | None = None, timeout: int | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=cwd, text=True, capture_output=True, timeout=timeout, check=False)


def load_task(instance_id: str) -> dict:
    for line in (ROOT / "data/tasks.jsonl").open():
        task = json.loads(line)
        if task["instance_id"] == instance_id:
            return task
    raise ValueError(f"Unknown instance ID: {instance_id}")


def start_workspace(task: dict, run_dir: Path) -> Path:
    workspace = run_dir / "workspace"
    if workspace.exists():
        try:
            shutil.rmtree(workspace)
        except PermissionError:
            cleanup = command([
                "docker", "run", "--rm", "--mount", f"type=bind,src={run_dir},dst=/cleanup",
                IMAGE, "rm", "-rf", "/cleanup/workspace",
            ], timeout=300)
            if cleanup.returncode:
                raise RuntimeError(f"Workspace cleanup failed: {cleanup.stderr}")
    workspace.mkdir(parents=True)
    snapshot = ROOT / "data/snapshots" / f"{task['instance_id']}.tgz"
    result = command(["tar", "-xzf", str(snapshot), "-C", str(workspace)])
    if result.returncode:
        raise RuntimeError(f"Snapshot extraction failed: {result.stderr}")
    head = command(["git", "rev-parse", "HEAD"], cwd=workspace)
    if head.returncode:
        raise RuntimeError(f"Snapshot has no valid Git HEAD: {head.stderr}")
    return workspace


def docker_args(workspace: Path, network: str = "none") -> list[str]:
    return [
        "--rm", f"--network={network}", "--memory=8g",
        "--env", "PIP_NO_INDEX=1", "--env", "HF_HUB_OFFLINE=1",
        "--mount", f"type=bind,src={workspace},dst=/workspace",
        "--mount", f"type=bind,src={ROOT / 'data/sandbox/setup.py'},dst=/sandbox/setup.py,readonly",
        "--mount", f"type=bind,src={ROOT / 'benchmarks/pin_fastapi.py'},dst=/sandbox/pin_fastapi.py,readonly",
    ]


def bootstrap(container_id: str, repo: str, log_path: Path, *, created_at: str) -> None:
    command(["docker", "exec", container_id, "git", "config", "--global", "--add", "safe.directory", "/workspace"])
    result = command(
        ["docker", "exec", "-w", "/workspace", container_id, "python", "/sandbox/setup.py", repo],
        timeout=1800,
    )
    log_path.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"Sandbox setup failed: {result.stdout[-4000:]} {result.stderr[-4000:]}")
    if repo.lower().endswith("/fastapi"):
        pinned = command(["docker", "exec", container_id, "python", "/sandbox/pin_fastapi.py"], timeout=300)
        with log_path.open("a") as log:
            log.write(pinned.stdout + pinned.stderr)
        if pinned.returncode:
            raise RuntimeError(f"FastAPI dependency pin failed: {pinned.stderr[-4000:]}")
        extras = command([
            "docker", "exec", container_id, "python", "-m", "pip", "install", "--no-index",
            "--find-links=/wheels", "inline-snapshot", "dirty-equals", "python-multipart",
            "ujson", "orjson", "sqlalchemy",
        ], timeout=300)
        with log_path.open("a") as log:
            log.write(extras.stdout + extras.stderr)
        if extras.returncode:
            raise RuntimeError(f"FastAPI test dependencies failed: {extras.stderr[-4000:]}")
    if repo.lower().endswith("/rich"):
        version = ("2.13.0" if created_at < "2024-01-01" else
                   "2.18.0" if created_at < "2025-01-01" else
                   "2.19.2" if created_at < "2026-01-01" else "2.20.0")
        packages = ["attrs"]
        wheel_name = next((ROOT / "data/wheels").glob(f"*ygments-{version}-*.whl")).name
        packages += [f"/wheels/{wheel_name}"]
        pinned = command([
            "docker", "exec", container_id, "python", "-m", "pip", "install", "--no-index",
            "--find-links=/wheels", "--no-deps", "--force-reinstall", *packages,
        ], timeout=300)
        with log_path.open("a") as log:
            log.write(pinned.stdout + pinned.stderr)
        if pinned.returncode:
            raise RuntimeError(f"Rich dependency pin failed: {pinned.stderr[-4000:]}")
    if repo.lower().endswith("/requests"):
        dependencies = command([
            "docker", "exec", container_id, "python", "-m", "pip", "install",
            "--no-index", "--find-links=/wheels", "urllib3", "idna", "certifi",
            "charset-normalizer", "pytest-httpbin==2.1.0", "httpbin==0.10.4",
            "pytest-mock", "trustme",
        ], timeout=300)
        with log_path.open("a") as log:
            log.write(dependencies.stdout + dependencies.stderr)
        if dependencies.returncode:
            raise RuntimeError(f"Requests dependencies failed: {dependencies.stderr[-4000:]}")
        if created_at < "2025-01-01":
            pinned = command([
                "docker", "exec", container_id, "python", "-m", "pip", "install", "--no-index",
                "--no-deps", "--force-reinstall", "/wheels/urllib3-1.26.20-py2.py3-none-any.whl",
            ], timeout=300)
            with log_path.open("a") as log:
                log.write(pinned.stdout + pinned.stderr)
            if pinned.returncode:
                raise RuntimeError(f"Requests dependency pin failed: {pinned.stderr[-4000:]}")
    result = command(
        ["docker", "exec", "-w", "/workspace", container_id, "sh", "-c", "git add -A && git commit -m baseline --allow-empty -q"],
        timeout=300,
    )
    if result.returncode:
        raise RuntimeError(f"Baseline commit failed: {result.stdout} {result.stderr}")


def collect_patch(workspace: Path) -> str:
    command(["git", "add", "-N", "."], cwd=workspace)
    result = command(["git", "diff", "HEAD", "--binary"], cwd=workspace)
    if result.returncode:
        raise RuntimeError(f"Patch extraction failed: {result.stderr}")
    return result.stdout


def run_mini(task: dict, harness: str, model: str, base_url: str, workspace: Path, run_dir: Path) -> dict:
    isolated_config = run_dir / "empty_mini_config"
    isolated_config.mkdir(exist_ok=True)
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(isolated_config)
    from minisweagent.agents import get_agent
    from minisweagent.config import get_config_from_spec
    from minisweagent.environments import get_environment
    from minisweagent.models import get_model

    config_path = (
        MINI / "src/minisweagent/config/benchmarks/swebench.yaml"
        if harness == "mini-swe-agent"
        else LIVE / "config/livesweagent.yaml"
    )
    config = get_config_from_spec(config_path)
    if harness == "mini-swe-agent":
        for key in ("system_template", "instance_template"):
            config["agent"][key] = config["agent"][key].replace("/testbed", "/workspace")
    config["agent"].update(step_limit=0, cost_limit=0.0, wall_time_limit_seconds=0)
    config["agent"]["output_path"] = str(run_dir / "trajectory.json")
    if harness == "live-swe-agent":
        config["agent"].update(agent_class="interactive", mode="yolo", confirm_exit=False)
        config["model"]["model_class"] = "litellm_textbased"
        config["model"]["action_regex"] = r"```bash\s*\n(.*?)\n```"
        config["model"]["observation_template"] = config["agent"]["action_observation_template"]
    if model == "muse-glimmer-30b":
        config["agent"]["system_template"] = "Reasoning strength: xhigh\n" + config["agent"]["system_template"]
    config["environment"] = {
        "environment_class": "docker",
        "image": IMAGE,
        "cwd": "/workspace",
        "run_args": docker_args(workspace, network="bridge" if task["repo"].lower().endswith("/requests") else "none"),
        "timeout": 86400,
        "container_timeout": "365d",
        "interpreter": ["bash", "-c"],
    }
    model_kwargs = config["model"].get("model_kwargs", {}) | {
        "api_base": base_url, "drop_params": True, "timeout": 86400,
        "max_tokens": 65536,
    }
    config["model"].update(
        model_name=f"hosted_vllm/{model}",
        cost_tracking="ignore_errors",
        model_kwargs=model_kwargs,
    )
    model_impl = get_model(config=config["model"])
    environment = get_environment(config["environment"])
    try:
        bootstrap(environment.container_id, task["repo"], run_dir / "sandbox_setup.log",
                  created_at=task["created_at"])
        agent = get_agent(model_impl, environment, config["agent"], default_type="default")
        prompt = task["problem_statement"]
        if task.get("hints_text", "").strip():
            prompt += "\n\nHints:\n" + task["hints_text"].strip()
        exit_data = agent.run(prompt)
        return {"exit": exit_data, "model_calls": agent.n_calls}
    finally:
        if environment.container_id:
            command(["docker", "exec", environment.container_id, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/workspace"], timeout=300)
        environment.cleanup()


def cli_prompt(task: dict) -> str:
    prompt = (
        f"Fix the following software engineering issue in the repository at /workspace. "
        "Inspect the code, make the needed source changes, run useful validation, and finish when done. "
        "The environment is offline and its dependencies are already installed.\n\n"
        f"Repository: {task['repo']}\n\nProblem statement:\n{task['problem_statement']}"
    )
    if task.get("hints_text", "").strip():
        prompt += "\n\nHints:\n" + task["hints_text"].strip()
    return prompt


def repeated_noop_command(events: Path) -> bool:
    if not events.exists():
        return False
    commands = []
    with events.open() as file:
        for line in deque(file, maxlen=500):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "command_execution":
                commands.append(item.get("command"))
    return len(commands) >= 100 and all(
        command == "/usr/bin/bash -lc '# I will call the tool.\n'" for command in commands[-100:]
    )


def run_cli(task: dict, harness: str, model: str, base_url: str, anthropic_url: str, context: int,
            workspace: Path, run_dir: Path) -> dict:
    binary = {
        "codex": Path(shutil.which("codex") or "").resolve(),
        "claude-code": Path(shutil.which("claude") or "").resolve(),
    }
    extra_mounts = []
    if harness in binary:
        if not binary[harness].is_file():
            raise FileNotFoundError(f"Missing {harness} CLI")
        extra_mounts += ["--mount", f"type=bind,src={binary[harness]},dst=/usr/local/bin/{'claude' if harness == 'claude-code' else 'codex'},readonly"]
    if harness == "pi":
        for path in (NODE, PI_PACKAGES):
            if not path.is_dir():
                raise FileNotFoundError(f"Missing Pi dependency: {path}")
        extra_mounts += [
            "--mount", f"type=bind,src={NODE},dst=/opt/node,readonly",
            "--mount", f"type=bind,src={PI_PACKAGES},dst=/opt/pi/node_modules,readonly",
        ]
    agent_config = run_dir / "agent_config"
    agent_config.mkdir(exist_ok=True)
    sessions = run_dir / "sessions"
    sessions.mkdir(exist_ok=True)
    extra_mounts += [
        "--mount", f"type=bind,src={agent_config},dst=/agent_config"
        + ("" if harness == "pi" else ",readonly"),
        "--mount", f"type=bind,src={sessions},dst=/sessions",
    ]
    if harness == "pi":
        (agent_config / "models.json").write_text(json.dumps({"providers": {"local": {
            "baseUrl": base_url, "api": "openai-completions", "apiKey": "local-placeholder",
            "models": [{"id": model, "name": model, "reasoning": True,
                        "thinkingLevelMap": {"xhigh": "xhigh", "max": "xhigh"},
                        "contextWindow": context, "maxTokens": min(65536, context // 2),
                        "input": ["text"], "cost": {"input": 0, "output": 0,
                                                     "cacheRead": 0, "cacheWrite": 0}}
                       ],
        }}}))
    container = command([
        "docker", "run", "-d", "--name", f"agent-{os.getpid()}-{task['instance_id']}",
        *docker_args(workspace, network="host"), *extra_mounts,
        "-w", "/workspace", IMAGE, "sleep", "365d",
    ])
    if container.returncode:
        raise RuntimeError(f"Agent container failed: {container.stderr}")
    container_id = container.stdout.strip()
    telemetry = None
    try:
        bootstrap(container_id, task["repo"], run_dir / "sandbox_setup.log",
                  created_at=task["created_at"])
        command(["docker", "exec", container_id, "mkdir", "-p", "/tmp/agent-home"])
        command(["docker", "exec", container_id, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/workspace", "/tmp/agent-home"])
        prompt = cli_prompt(task)
        env = ["-e", "HOME=/tmp/agent-home", "-e", "HF_HUB_OFFLINE=1",
               "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1"]
        if harness in ("codex", "claude-code"):
            telemetry_stderr = (run_dir / "telemetry_stderr.log").open("w")
            telemetry = subprocess.Popen([
                sys.executable, str(ROOT / "benchmarks/telemetry_proxy.py"),
                "--upstream", base_url if harness == "codex" else anthropic_url,
                "--output", str(run_dir / "llm_requests.jsonl"),
            ], stdout=subprocess.PIPE, stderr=telemetry_stderr, text=True)
            telemetry_stderr.close()
            port = telemetry.stdout.readline().strip() if telemetry.stdout else ""
            if not port.isdigit():
                raise RuntimeError("Telemetry proxy did not start")
            telemetry_url = f"http://127.0.0.1:{port}"
        if harness == "codex":
            cli = [
                "codex", "exec", "--json", "--ephemeral", "--ignore-user-config",
                "--dangerously-bypass-approvals-and-sandbox", "--skip-git-repo-check",
                "-C", "/workspace", "-m", model,
                "-c", 'model_provider="local"',
                "-c", 'model_providers.local.name="Local vLLM"',
                "-c", f'model_providers.local.base_url="{telemetry_url}/v1"',
                "-c", 'model_providers.local.wire_api="responses"',
                "-c", f"model_context_window={context}",
                "-c", 'model_reasoning_effort="xhigh"',
            ]
            if model == "muse-glimmer-30b":
                cli += ["-c", 'developer_instructions="Reasoning strength: xhigh"']
            cli.append(prompt)
        elif harness == "claude-code":
            client_model = "claude-opus-5-5"
            env += ["-e", f"ANTHROPIC_BASE_URL={telemetry_url}",
                    "-e", "ANTHROPIC_AUTH_TOKEN=local-placeholder",
                    "-e", f"ANTHROPIC_MODEL={client_model}"]
            cli = ["claude", "-p", "--output-format", "stream-json", "--verbose",
                   "--dangerously-skip-permissions", "--effort", "max",
                   "--disallowedTools", "WebFetch,WebSearch", "--model", client_model]
            if model == "muse-glimmer-30b":
                cli += ["--append-system-prompt", "Reasoning strength: xhigh"]
            cli.append(prompt)
        elif harness == "pi":
            env += ["-e", "PI_CODING_AGENT_DIR=/agent_config",
                    "-e", "PATH=/opt/node/bin:/usr/local/bin:/usr/bin:/bin"]
            cli = ["/opt/node/bin/node", "/opt/pi/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js",
                   "--print", "--mode", "json", "--session-dir", "/sessions",
                   "--provider", "local", "--model", model, "--thinking", "max"]
            system_suffix = "When the task is complete, reply in plain text without calling any tool."
            if model == "muse-glimmer-30b":
                system_suffix += " Reasoning strength: xhigh."
            cli += ["--append-system-prompt", system_suffix]
            cli.append(prompt)
        else:
            raise ValueError(harness)
        log_path = run_dir / "events.jsonl"
        stderr_path = run_dir / "cli_stderr.log"
        with log_path.open("w") as log, stderr_path.open("w") as stderr:
            process = subprocess.Popen(
                ["docker", "exec", "-u", f"{os.getuid()}:{os.getgid()}", "-w", "/workspace", *env,
                 container_id, *cli], stdout=log, stderr=stderr, text=True,
            )
            while True:
                try:
                    exit_code = process.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    if harness == "codex" and repeated_noop_command(log_path):
                        (run_dir / "intervention.json").write_text(json.dumps({
                            "kind": "repetitive_noop_tool_loop",
                            "intervened_at": datetime.now(timezone.utc).isoformat(),
                            "action": "terminated docker exec after 100 identical no-op commands",
                        }, indent=2))
                        process.terminate()
                        try:
                            exit_code = process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            exit_code = process.wait()
                        break
        return {"exit_code": exit_code, "cli_stderr_tail": stderr_path.read_text()[-3000:]}
    finally:
        if telemetry is not None:
            telemetry.terminate()
            telemetry.wait(timeout=10)
        command(["docker", "exec", container_id, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/workspace"], timeout=300)
        command(["docker", "rm", "-f", container_id], timeout=300)


def test_targets(test_patch: str) -> list[str]:
    return sorted({
        line[6:].strip()
        for line in test_patch.splitlines()
        if line.startswith("+++ b/") and line[6:].strip() != "/dev/null"
    })


def verify(task: dict, patch: str, run_dir: Path) -> dict:
    """Reapply the generated patch and hidden tests in an isolated fresh snapshot."""
    workspace = start_workspace(task, run_dir / "verification")
    targets = test_targets(task["test_patch"])
    exclusions = ENVIRONMENT_EXCLUSIONS.get(task["instance_id"], [])
    artifacts = run_dir / "verification_patches"
    artifacts.mkdir(exist_ok=True)
    (artifacts / "agent.patch").write_text(patch.rstrip("\n") + "\n")
    (artifacts / "test.patch").write_text(task["test_patch"].rstrip("\n") + "\n")
    container = command([
        "docker", "run", "-d", "--name", f"verify-{os.getpid()}-{task['instance_id']}",
        *docker_args(workspace, network="bridge" if task["repo"].lower().endswith("/requests") else "none"),
        "--mount", f"type=bind,src={artifacts},dst=/artifacts,readonly",
        "-w", "/workspace", IMAGE, "sleep", "365d",
    ])
    if container.returncode:
        raise RuntimeError(f"Verification container failed: {container.stderr}")
    container_id = container.stdout.strip()
    try:
        bootstrap(container_id, task["repo"], run_dir / "verification_setup_initial.log",
                  created_at=task["created_at"])
        if patch:
            apply_attempts = [
                ["git", "apply", "--unsafe-paths", "/artifacts/agent.patch"],
                ["git", "apply", "--unsafe-paths", "--3way", "/artifacts/agent.patch"],
                ["git", "apply", "--unsafe-paths", "--ignore-space-change", "--ignore-whitespace", "/artifacts/agent.patch"],
                ["git", "apply", "--unsafe-paths", "--recount", "/artifacts/agent.patch"],
            ]
            attempts = []
            for attempt in apply_attempts:
                result = command(["docker", "exec", "-w", "/workspace", container_id, *attempt])
                attempts.append({"command": attempt, "exit_code": result.returncode, "stderr": result.stderr[-2000:]})
                if result.returncode == 0:
                    break
            else:
                return {"resolved": False, "failure_stage": "agent_patch_apply", "apply_attempts": attempts}
        if targets:
            command(["docker", "exec", "-w", "/workspace", container_id, "git", "checkout", "HEAD", "--", *targets])
            command(["docker", "exec", "-w", "/workspace", container_id, "git", "clean", "-f", "--", *targets])
        test_apply = command(["docker", "exec", "-w", "/workspace", container_id, "git", "apply", "--unsafe-paths", "/artifacts/test.patch"])
        if test_apply.returncode:
            return {"resolved": False, "failure_stage": "test_patch_apply", "error": test_apply.stderr[-4000:]}
        setup = command(["docker", "exec", "-w", "/workspace", container_id,
                         "python", "/sandbox/setup.py", "--fast-path", task["repo"]])
        (run_dir / "verification_setup.log").write_text(setup.stdout + setup.stderr)
        pytest_args = [
            "docker", "exec", "-w", "/workspace", "-e", "PYTHONSAFEPATH=1", container_id,
            "python", "-m", "pytest", *targets, "-o", "addopts=--import-mode=importlib", "-o", "timeout=120",
            "-o", "norecursedirs=.* build dist venv", "-o", "python_classes=Test* *Test", "-q",
        ]
        if exclusions:
            pytest_args += ["-k", " and ".join(f"not {name}" for name in exclusions)]
        pytest = command(pytest_args)
        (run_dir / "verification_pytest.log").write_text(pytest.stdout + pytest.stderr)
        return {"resolved": pytest.returncode == 0, "pytest_exit_code": pytest.returncode,
                "test_targets": targets, "excluded_tests": exclusions,
                "failure_stage": None if pytest.returncode == 0 else "pytest"}
    finally:
        command(["docker", "exec", container_id, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/workspace"], timeout=300)
        command(["docker", "rm", "-f", container_id], timeout=300)
        shutil.rmtree(run_dir / "verification", ignore_errors=True)
        shutil.rmtree(artifacts, ignore_errors=True)


def summarize_usage(trajectory_path: Path) -> dict:
    if not trajectory_path.exists():
        return {}
    trajectory = json.loads(trajectory_path.read_text())
    usages = []
    for message in trajectory.get("messages", []):
        response = message.get("extra", {}).get("response", {})
        if isinstance(response, dict) and isinstance(response.get("usage"), dict):
            usage = response["usage"].copy()
            choices = response.get("choices") or []
            usage["finish_reason"] = choices[0].get("finish_reason") if choices else None
            usages.append(usage)
    return {
        "llm_calls_with_usage": len(usages),
        "prompt_tokens": sum(u.get("prompt_tokens", 0) or 0 for u in usages),
        "completion_tokens": sum(u.get("completion_tokens", 0) or 0 for u in usages),
        "reasoning_tokens": sum(
            (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
            for u in usages
        ),
        "peak_prompt_tokens": max((u.get("prompt_tokens", 0) or 0 for u in usages), default=0),
        "length_limited_calls": sum(u.get("finish_reason") == "length" for u in usages),
        "stop_reason_counts": dict(Counter(u.get("finish_reason") for u in usages if u.get("finish_reason"))),
        "per_call_usage": usages,
    }


def summarize_cli_usage(log_path: Path, harness: str) -> dict:
    calls = []
    final_usage = None
    for line in log_path.open() if log_path.exists() else []:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if harness == "codex" and event.get("type") == "turn.completed":
            usage = event.get("usage", {})
            calls.append({"input": usage.get("input_tokens", 0),
                          "output": usage.get("output_tokens", 0),
                          "reasoning": usage.get("reasoning_output_tokens", 0),
                          "cached_input": usage.get("cached_input_tokens", 0),
                          "scope": "whole_turn"})
        elif harness == "claude-code" and event.get("type") == "assistant":
            usage = event.get("message", {}).get("usage", {})
            calls.append({"input": (usage.get("input_tokens", 0)
                                    + usage.get("cache_read_input_tokens", 0)
                                    + usage.get("cache_creation_input_tokens", 0)),
                          "output": usage.get("output_tokens", 0),
                          "cached_input": usage.get("cache_read_input_tokens", 0),
                          "scope": "llm_call"})
        elif harness == "claude-code" and event.get("type") == "result":
            final_usage = event.get("usage")
        elif harness == "pi" and event.get("type") == "message_end":
            message = event.get("message", {})
            if message.get("role") == "assistant":
                usage = message.get("usage", {})
                calls.append({"input": usage.get("input", 0), "output": usage.get("output", 0),
                              "reasoning": usage.get("reasoning", 0),
                              "cached_input": usage.get("cacheRead", 0),
                              "stop_reason": message.get("stopReason"),
                              "raw_stop_reason": message.get("rawStopReason"),
                              "scope": "llm_call"})
    per_call = harness != "codex"
    if harness == "claude-code" and final_usage and not any(
        call["input"] or call["output"] for call in calls
    ):
        calls = [{"input": final_usage.get("input_tokens", 0),
                  "output": final_usage.get("output_tokens", 0),
                  "cached_input": final_usage.get("cache_read_input_tokens", 0),
                  "scope": "whole_turn"}]
        per_call = False
    return {
        "usage_source": "cli_events",
        "usage_scope": "llm_call" if per_call else "whole_turn",
        "reported_calls": len(calls),
        "prompt_tokens": sum(c["input"] for c in calls),
        "completion_tokens": sum(c["output"] for c in calls),
        "reasoning_tokens": sum(c.get("reasoning", 0) for c in calls),
        "peak_prompt_tokens": max((c["input"] for c in calls), default=0) if per_call else None,
        "stop_reason_counts": dict(Counter(c.get("stop_reason") for c in calls if c.get("stop_reason"))),
        "per_call_usage": calls,
    }


def summarize_telemetry(log_path: Path) -> dict:
    if not log_path.exists():
        return {}
    calls = []
    request_count = 0
    failed_requests = 0
    api_kind = "responses"
    for line in log_path.open():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        path = urlsplit(entry.get("path", "")).path
        if not path.endswith(("/responses", "/messages")):
            continue
        if path.endswith("/messages"):
            api_kind = "messages"
        request_count += 1
        if entry.get("status", 500) >= 400:
            failed_requests += 1
        usage = entry.get("usage") or {}
        if not usage:
            continue
        calls.append({
            "input": usage.get("input_tokens", usage.get("prompt_tokens", 0)),
            "output": usage.get("output_tokens", usage.get("completion_tokens", 0)),
            "reasoning": (usage.get("output_tokens_details") or {}).get("reasoning_tokens"),
            "cached_input": (usage.get("input_tokens_details") or {}).get(
                "cached_tokens", usage.get("cache_read_input_tokens")),
            "elapsed_seconds": entry.get("elapsed_seconds"),
            "scope": "llm_call",
        })
    if not calls:
        return {}
    return {
        "usage_source": f"local_{api_kind}_proxy", "usage_scope": "llm_call",
        "request_count": request_count, "failed_requests": failed_requests,
        "reported_calls": len(calls),
        "prompt_tokens": sum(call["input"] for call in calls),
        "completion_tokens": sum(call["output"] for call in calls),
        "reasoning_tokens": (sum(call["reasoning"] for call in calls)
                             if all(call["reasoning"] is not None for call in calls) else None),
        "peak_prompt_tokens": max(call["input"] for call in calls),
        "per_call_usage": calls,
    }


def harness_version(harness: str) -> str:
    if harness in ("mini-swe-agent", "live-swe-agent"):
        directory = MINI if harness == "mini-swe-agent" else LIVE
        return command(["git", "rev-parse", "HEAD"], cwd=directory).stdout.strip()
    if harness == "pi":
        return "0.87.1 (npm package)"
    executable = "claude" if harness == "claude-code" else "codex"
    return command([executable, "--version"]).stdout.strip()


def model_revision(model: str) -> str:
    if model == "gemma-4-31b-it-qat-w4a16-ct":
        return "kaggle:google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2"
    metadata = ROOT / "models" / model / ".cache/huggingface/download/config.json.metadata"
    try:
        return metadata.read_text().splitlines()[0]
    except (OSError, IndexError):
        return "unknown"


def grader_image_id() -> str:
    return command(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"]).stdout.strip()


def preserve_prior_attempt(run_dir: Path) -> Path | None:
    names = ("result.json", "trajectory.json", "events.jsonl", "llm_requests.jsonl",
             "sandbox_setup.log", "telemetry_stderr.log", "cli_stderr.log", "agent.patch",
             "intervention.json")
    workspace = run_dir / "workspace"
    if not any((run_dir / name).exists() for name in names) and not workspace.exists():
        return None
    archive = run_dir / "prior_attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive.mkdir(parents=True)
    for name in names:
        path = run_dir / name
        if path.exists():
            shutil.copy2(path, archive / name)
    if workspace.exists():
        patch = command(["git", "diff", "--binary", "HEAD"], cwd=workspace)
        if patch.returncode == 0:
            (archive / "workspace.patch").write_text(patch.stdout)
    return archive


def main() -> None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
                "VLLM_API_KEY"):
        os.environ.pop(key, None)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--harness", choices=["mini-swe-agent", "live-swe-agent", "codex", "claude-code", "pi"], required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--base-url", required=True, help="Local OpenAI-compatible vLLM URL ending in /v1")
    parser.add_argument("--anthropic-url", default="http://127.0.0.1:4000", help="Local Anthropic-compatible proxy for Claude Code")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--context", type=int, default=262144)
    args = parser.parse_args()
    task = load_task(args.instance)
    run_dir = ROOT / "benchmarks/results" / args.model / args.harness / args.instance
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / "result.json"
    if output.exists() and not args.force:
        try:
            cached = json.loads(output.read_text())
            if cached.get("status") == "complete":
                image_id = grader_image_id()
                if cached.get("grader_version") != GRADER_VERSION or cached.get("grader_image_id") != image_id:
                    cached["verification"] = verify(task, (run_dir / "agent.patch").read_text(), run_dir)
                    cached["grader_version"] = GRADER_VERSION
                    cached["grader_image_id"] = image_id
                    output.write_text(json.dumps(cached, indent=2))
                print(output)
                return
        except (OSError, json.JSONDecodeError):
            pass
    prior_attempt = preserve_prior_attempt(run_dir)
    (run_dir / "intervention.json").unlink(missing_ok=True)
    started = time.time()
    record = {
        "status": "running",
        "runner_pid": os.getpid(),
        "instance_id": args.instance,
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "model": args.model,
        "model_revision": model_revision(args.model),
        "harness": args.harness,
        "server_url": args.base_url,
        "anthropic_proxy_url": args.anthropic_url if args.harness == "claude-code" else None,
        "context_window": args.context,
        "requested_reasoning_effort": {"codex": "xhigh", "claude-code": "max",
                                       "pi": "max"}.get(args.harness, "model_server_default"),
        "max_output_tokens_per_call": 65536 if args.harness in ("mini-swe-agent", "live-swe-agent", "pi") else None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "harness_version": harness_version(args.harness),
        "runner_revision": command(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip(),
        "prior_attempt_path": str(prior_attempt) if prior_attempt else None,
        "disabled_harness_tools": ["WebFetch", "WebSearch"] if args.harness == "claude-code" else [],
        "client_model_alias": "claude-opus-5-5" if args.harness == "claude-code" else None,
        "grader_version": GRADER_VERSION,
        "grader_image_id": grader_image_id(),
    }
    output.write_text(json.dumps(record, indent=2))
    workspace = None
    try:
        workspace = start_workspace(task, run_dir)
        record["snapshot_head"] = command(["git", "rev-parse", "HEAD"], cwd=workspace).stdout.strip()
        if args.harness in ("mini-swe-agent", "live-swe-agent"):
            record.update(run_mini(task, args.harness, args.model, args.base_url, workspace, run_dir))
            record["usage"] = summarize_usage(run_dir / "trajectory.json")
        else:
            record.update(run_cli(task, args.harness, args.model, args.base_url, args.anthropic_url,
                                  args.context, workspace, run_dir))
            cli_usage = summarize_cli_usage(run_dir / "events.jsonl", args.harness)
            if args.harness in ("codex", "claude-code"):
                record["usage"] = summarize_telemetry(run_dir / "llm_requests.jsonl") or cli_usage
                record["cli_usage"] = cli_usage
            else:
                record["usage"] = cli_usage
            if record.get("exit_code") and not record["usage"].get("reported_calls"):
                raise RuntimeError("Agent CLI exited before its first successful model call")
        patch = collect_patch(workspace)
        (run_dir / "agent.patch").write_text(patch)
        record["patch_bytes"] = len(patch.encode())
        numstat = command(["git", "diff", "--numstat", "HEAD"], cwd=workspace).stdout
        changes = [line.split("\t", 2) for line in numstat.splitlines() if line.count("\t") >= 2]
        record["changed_files"] = [change[2] for change in changes]
        record["lines_added"] = sum(int(change[0]) for change in changes if change[0].isdigit())
        record["lines_deleted"] = sum(int(change[1]) for change in changes if change[1].isdigit())
        record["verification"] = verify(task, patch, run_dir)
        record["status"] = "complete"
    except Exception as exc:
        record.update(status="error", error_type=type(exc).__name__, error=str(exc))
        if args.harness in ("mini-swe-agent", "live-swe-agent"):
            record.setdefault("usage", summarize_usage(run_dir / "trajectory.json"))
        else:
            cli_usage = summarize_cli_usage(run_dir / "events.jsonl", args.harness)
            record.setdefault("usage", summarize_telemetry(run_dir / "llm_requests.jsonl") or cli_usage
                              if args.harness in ("codex", "claude-code") else cli_usage)
        if workspace and workspace.exists():
            try:
                patch = collect_patch(workspace)
                (run_dir / "agent.patch").write_text(patch)
            except Exception:
                pass
    finally:
        if record["status"] == "running":
            record["status"] = "interrupted"
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["elapsed_seconds"] = time.time() - started
        output.write_text(json.dumps(record, indent=2))
        if record.get("status") == "complete" and workspace and workspace.exists():
            shutil.rmtree(workspace, ignore_errors=True)
        print(output)


if __name__ == "__main__":
    main()
