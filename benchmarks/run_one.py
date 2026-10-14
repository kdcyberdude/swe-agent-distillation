"""Run one Kaggle task with a local mini-SWE-agent or live-swe-agent model."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from retain_inference import retain_episode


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
    lab_limits = (["--cpus=2", "--pids-limit=256", "--ulimit", "fsize=1073741824:1073741824"]
                  if os.environ.get("GRPO_LAB_BOUNDED_DOCKER") == "1" else [])
    return [
        "--rm", f"--network={network}", "--memory=8g",
        *lab_limits,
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


def run_mini(task: dict, harness: str, model: str, api_base: str, context: int,
             workspace: Path, run_dir: Path, *, tokenize_base: str | None = None,
             history_mode: str | None = None, max_output_tokens: int | None = None,
             temperature: float | None = None, top_p: float | None = None,
             seed: int | None = None, max_steps: int | None = None,
             tool_timeout_seconds: int | None = None,
             compaction_threshold: int = 24576, summary_max_tokens: int = 2048,
             capture_training_data: bool = False, rollout_id: str = "",
             checkpoint_id: str = "", served_model_alias: str | None = None,
             summary_model_alias: str | None = None, policy_version: str = "base",
             summary_checkpoint_id: str = "") -> dict:
    manager = None
    isolated_config = run_dir / "empty_mini_config"
    isolated_config.mkdir(exist_ok=True)
    os.environ["MSWEA_GLOBAL_CONFIG_DIR"] = str(isolated_config)
    import litellm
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
    if max_steps is not None:
        config["agent"]["step_limit"] = max_steps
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
        "timeout": tool_timeout_seconds + 30 if tool_timeout_seconds is not None else 86400,
        "container_timeout": "365d",
        "interpreter": (["timeout", "--signal=TERM", "--kill-after=10s",
                         f"{tool_timeout_seconds}s", "bash", "-c"]
                        if tool_timeout_seconds is not None else ["bash", "-c"]),
    }
    model_kwargs = config["model"].get("model_kwargs", {}) | {
        "api_base": api_base, "drop_params": True, "timeout": 86400,
        "max_tokens": max_output_tokens or 65536,
    }
    if temperature is not None:
        model_kwargs["temperature"] = temperature
    if top_p is not None:
        model_kwargs["top_p"] = top_p
    if seed is not None:
        model_kwargs["seed"] = seed
    if capture_training_data:
        capture_body = {"return_token_ids": True, "return_tokens_as_token_ids": True}
        if os.environ.get("GRPO_LAB_BOUNDED_DOCKER") == "1":
            capture_body["top_k"] = 0
        model_kwargs.update(logprobs=True, top_logprobs=0, extra_body=capture_body)
    config["model"].update(
        model_name=f"hosted_vllm/{served_model_alias or model}",
        cost_tracking="ignore_errors",
        model_kwargs=model_kwargs,
    )
    model_impl = get_model(config=config["model"])
    context_window_retries = []
    original_query = model_impl._query

    def query_with_context_headroom(messages, **kwargs):
        requested = int(kwargs.get("max_tokens", model_impl.config.model_kwargs.get("max_tokens", 65536)))
        while True:
            try:
                return original_query(messages, **(kwargs | {"max_tokens": requested}))
            except litellm.exceptions.ContextWindowExceededError as exc:
                match = re.search(r"contains at least (\d+) input tokens", str(exc))
                if not match:
                    raise
                input_tokens = int(match.group(1))
                available = context - input_tokens - 256
                if available < 1024 or available >= requested:
                    raise
                context_window_retries.append({
                    "input_tokens_at_least": input_tokens,
                    "max_tokens_reduced_from": requested,
                    "max_tokens_reduced_to": available,
                })
                requested = available

    if history_mode is None:
        model_impl._query = query_with_context_headroom
    else:
        from resum_context import ContextManager
        from minisweagent.models.utils.actions_toolcall import BASH_TOOL

        if capture_training_data:
            def recording_query(messages, **kwargs):
                response = original_query(messages, **kwargs)
                raw = response.model_dump(mode="json")
                choice = raw.get("choices", [{}])[0]
                prompt_ids = raw.get("prompt_token_ids")
                output_ids = choice.get("token_ids")
                if output_ids is None:
                    output_ids = (choice.get("provider_specific_fields") or {}).get("token_ids")
                logprobs = (choice.get("logprobs") or {}).get("content")
                selected_logprobs = [item.get("logprob") for item in logprobs] if isinstance(logprobs, list) else None
                eligible = (isinstance(prompt_ids, list) and isinstance(output_ids, list)
                            and prompt_ids == manager.last_token_ids
                            and isinstance(logprobs, list) and len(logprobs) == len(output_ids)
                            and all(item.get("token") == f"token_id:{token_id}"
                                    and isinstance(logprob, (int, float)) and math.isfinite(logprob)
                                    for item, token_id, logprob in zip(logprobs, output_ids,
                                                                       selected_logprobs or [])))
                ineligible_reason = None if eligible else "missing or mismatched exact token IDs/logprobs"
                with (run_dir / "training_calls.jsonl").open("a") as stream:
                    stream.write(json.dumps({"task_id": task["instance_id"],
                                             "rollout_id": rollout_id,
                                             "segment_index": manager.current_request_index,
                                             "request_kind": "agent",
                                             "policy_version": policy_version,
                                             "policy_base": model,
                                             "policy_precision": "quantized" if "qat" in model else "bf16",
                                             "served_model": served_model_alias or model,
                                             "checkpoint_id": checkpoint_id,
                                             "training_eligible": eligible,
                                             "ineligible_reason": ineligible_reason,
                                             "prompt_token_ids": prompt_ids,
                                             "completion_token_ids": output_ids,
                                             "selected_logprobs": selected_logprobs,
                                             "response": raw,
                                             "sampling": {"temperature": temperature,
                                                          "top_p": top_p, "seed": seed,
                                                          "top_k": 0 if os.environ.get("GRPO_LAB_BOUNDED_DOCKER") == "1" else None,
                                                          "max_tokens": kwargs.get("max_tokens")}}) + "\n")
                return response
            model_impl._query = recording_query
        model_query = model_impl.query
        summary_kwargs = {key: value for key, value in model_kwargs.items()
                          if key not in ("max_tokens", "logprobs", "top_logprobs", "extra_body")}
        summary_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

        def summary_query(messages, *, max_tokens):
            return litellm.completion(model=f"hosted_vllm/{summary_model_alias or model}", messages=messages,
                                      max_tokens=max_tokens, **summary_kwargs)

        manager = ContextManager(
            model=served_model_alias or model,
            policy_base=model, summary_model=summary_model_alias or model,
            policy_version=policy_version, summary_checkpoint_id=summary_checkpoint_id,
            tokenize_base=tokenize_base or api_base, run_dir=run_dir,
            task_id=task["instance_id"], rollout_id=rollout_id,
            checkpoint_id=checkpoint_id,
            policy_precision="quantized" if "qat" in model else "bf16",
            mode=history_mode, context=context, max_output_tokens=max_output_tokens or 65536,
            threshold=compaction_threshold, summary_max_tokens=summary_max_tokens,
            temperature=temperature, top_p=top_p, seed=seed,
            tool_schema=None if harness == "live-swe-agent" else BASH_TOOL,
            prepare_messages=model_impl._prepare_messages_for_api,
            model_query=model_query, summary_query=summary_query,
            lab_exact_ceiling=os.environ.get("GRPO_LAB_EXACT_CONTEXT") == "1")
        model_impl.query = manager.query
    environment = get_environment(config["environment"])
    try:
        bootstrap(environment.container_id, task["repo"], run_dir / "sandbox_setup.log",
                  created_at=task["created_at"])
        agent = get_agent(model_impl, environment, config["agent"], default_type="default")
        prompt = task["problem_statement"]
        if task.get("hints_text", "").strip():
            prompt += "\n\nHints:\n" + task["hints_text"].strip()
        exit_data = agent.run(prompt)
        result = {"exit": exit_data, "model_calls": agent.n_calls,
                  "context_window_retries": context_window_retries}
        if history_mode is not None:
            result["context_management"] = manager.stats
        return result
    finally:
        if manager is not None:
            (run_dir / "context_stats.json").write_text(json.dumps(manager.stats, indent=2))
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


def run_cli(task: dict, harness: str, model: str, telemetry_url: str, context: int,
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
            "baseUrl": f"{telemetry_url}/v1", "api": "openai-completions", "apiKey": "local-placeholder",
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
    try:
        bootstrap(container_id, task["repo"], run_dir / "sandbox_setup.log",
                  created_at=task["created_at"])
        command(["docker", "exec", container_id, "mkdir", "-p", "/tmp/agent-home"])
        command(["docker", "exec", container_id, "chown", "-R", f"{os.getuid()}:{os.getgid()}", "/workspace", "/tmp/agent-home"])
        prompt = cli_prompt(task)
        env = ["-e", "HOME=/tmp/agent-home", "-e", "HF_HUB_OFFLINE=1",
               "-e", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1"]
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
    calls: dict[str, dict] = {}
    legacy_calls = []
    for line in log_path.open():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("event", "").startswith("model_call_"):
            call = calls.setdefault(entry.get("call_id", str(len(calls))), {})
            if entry["event"] == "model_call_started":
                call.update(entry)
                call["status"] = "in_progress"
            elif entry["event"] == "model_call_progress":
                call.update({key: entry[key] for key in (
                    "timestamp_utc", "elapsed_seconds", "response_bytes", "response_chunks",
                    "first_response_chunk_seconds", "first_output_event_seconds",
                    "stream_event_count") if key in entry})
            else:
                call.update(entry)
                call["http_status"] = entry.get("status")
                call["status"] = "failed" if entry["event"] == "model_call_failed" else "completed"
            continue
        path = urlsplit(entry.get("path", "")).path
        if not path.endswith(("/responses", "/messages", "/chat/completions", "/completions")):
            continue
        entry["http_status"] = entry.get("status")
        entry["status"] = "failed" if entry.get("status", 500) >= 400 else "completed"
        entry["api_kind"] = (
            "messages" if path.endswith("/messages") else
            "chat_completions" if path.endswith("/chat/completions") else
            "completions" if path.endswith("/completions") else "responses"
        )
        legacy_calls.append(entry)

    all_calls = sorted([*calls.values(), *legacy_calls],
                       key=lambda call: call.get("started_at", call.get("timestamp_utc", "")))
    api_kinds = sorted({call.get("api_kind", "unknown") for call in all_calls})
    usage_calls = []
    per_call = []
    for call in all_calls:
        usage = call.get("usage") or {}
        input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
        output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
        reasoning_tokens = (usage.get("output_tokens_details") or
                            usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        cached_input = (usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens", usage.get("cache_read_input_tokens"))
        item = {
            "call_id": call.get("call_id"),
            "api_kind": call.get("api_kind"),
            "status": call.get("status"),
            "http_status": call.get("http_status"),
            "started_at": call.get("started_at"),
            "finished_at": call.get("finished_at"),
            "elapsed_seconds": call.get("elapsed_seconds"),
            "first_response_chunk_seconds": call.get("first_response_chunk_seconds"),
            "first_output_event_seconds": call.get("first_output_event_seconds"),
            "response_chunks": call.get("response_chunks"),
            "response_bytes": call.get("response_bytes"),
            "stream_event_count": call.get("stream_event_count"),
            "requested_parameters": call.get("requested_parameters", {}),
            "forwarded_parameters": call.get("forwarded_parameters", {}),
            "response": call.get("response", {}),
            "usage": usage,
            "error": call.get("error"),
        }
        per_call.append(item)
        if input_tokens is not None or output_tokens is not None:
            usage_calls.append({
                "input": input_tokens or 0,
                "output": output_tokens or 0,
                "reasoning": reasoning_tokens,
                "cached_input": cached_input,
                "elapsed_seconds": call.get("elapsed_seconds"),
                "requested_parameters": call.get("requested_parameters", {}),
                "forwarded_parameters": call.get("forwarded_parameters", {}),
                "status": call.get("status"),
                "scope": "llm_call",
            })
    if not all_calls:
        return {}
    return {
        "schema_version": 1,
        "usage_source": f"local_{'_'.join(api_kinds)}_proxy", "usage_scope": "llm_call",
        "request_count": len(all_calls),
        "failed_requests": sum(call.get("status") == "failed" for call in all_calls),
        "in_progress_requests": sum(call.get("status") == "in_progress" for call in all_calls),
        "reported_calls": len(usage_calls),
        "prompt_tokens": sum(call["input"] for call in usage_calls),
        "completion_tokens": sum(call["output"] for call in usage_calls),
        "reasoning_tokens": (sum(call["reasoning"] for call in usage_calls)
                             if usage_calls and all(call["reasoning"] is not None for call in usage_calls) else None),
        "peak_prompt_tokens": max((call["input"] for call in usage_calls), default=None),
        "per_call_usage": usage_calls,
        "per_call": per_call,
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


def start_telemetry_proxy(upstream: str, run_dir: Path, metadata: dict) -> tuple[subprocess.Popen, str]:
    stderr_path = (run_dir / "telemetry_stderr.log").open("w")
    process = subprocess.Popen([
        sys.executable, str(ROOT / "benchmarks/telemetry_proxy.py"),
        "--upstream", upstream,
        "--output", str(run_dir / "llm_requests.jsonl"),
        "--metadata-json", json.dumps(metadata),
    ], stdout=subprocess.PIPE, stderr=stderr_path, text=True)
    stderr_path.close()
    port = process.stdout.readline().strip() if process.stdout else ""
    if not port.isdigit():
        stop_telemetry_proxy(process)
        raise RuntimeError("Telemetry proxy did not start")
    return process, f"http://127.0.0.1:{port}"


def stop_telemetry_proxy(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def preserve_prior_attempt(run_dir: Path) -> Path | None:
    names = ("result.json", "trajectory.json", "events.jsonl", "llm_requests.jsonl",
             "sandbox_setup.log", "telemetry_stderr.log", "cli_stderr.log", "agent.patch",
             "intervention.json", "server_config.json", "context_requests.jsonl",
             "context_events.jsonl", "context_stats.json", "training_calls.jsonl")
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
    retain_episode(archive)
    return archive


def validate_qat_updated_policy(args: argparse.Namespace) -> None:
    """Fail closed on local rank-32 QAT adapter provenance before any workspace starts."""
    model = "gemma-4-31b-it-qat-w4a16-ct"
    if (args.model != model or args.harness != "mini-swe-agent" or
            args.history_mode != "summary" or not args.capture_training_data or
            os.environ.get("GRPO_LAB_BOUNDED_DOCKER") != "1"):
        raise ValueError("QAT updates require the lab-bounded mini-SWE summary capture path")
    if args.server_config is None:
        raise ValueError("QAT updates require --server-config")
    base = (ROOT / "models" / model).resolve()
    config = json.loads(args.server_config.read_text())
    argv = config.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or any(not isinstance(item, str) for item in argv):
        raise ValueError("QAT server argv is missing")
    def option(name: str) -> str:
        if argv.count(name) != 1 or argv.index(name) + 1 >= len(argv):
            raise ValueError(f"QAT server must specify one {name}")
        return argv[argv.index(name) + 1]
    endpoint = urlsplit(args.base_url)
    if (Path(config.get("model_path", "")).resolve() != base or
            Path(argv[2]).resolve() != base or option("--served-model-name") != model or
            endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost", "::1") or
            endpoint.path.rstrip("/") != "/v1" or
            option("--host") != endpoint.hostname or option("--port") != str(endpoint.port or 80) or
            int(option("--max-model-len")) < args.context):
        raise ValueError("QAT server model, alias, endpoint, or context differs")
    if "--enable-lora" not in argv or int(option("--max-lora-rank")) < 32:
        raise ValueError("QAT server must enable rank-32 LoRA")
    module = option("--lora-modules")
    module_start = argv.index("--lora-modules") + 1
    module_end = next((i for i in range(module_start, len(argv)) if argv[i].startswith("--")), len(argv))
    if module_end != module_start + 1:
        raise ValueError("QAT evaluation requires exactly one served adapter")
    if not module.startswith(args.served_model_alias + "="):
        raise ValueError("QAT adapter alias differs from server module")
    directory = Path(module.split("=", 1)[1]).resolve(strict=True)
    state = json.loads((directory / "training_state.json").read_text())
    adapter = json.loads((directory / "adapter_config.json").read_text())
    manifest = json.loads((directory / "adapter_manifest.json").read_text())
    if ((state.get("rank"), state.get("alpha")) != (32, 64) or
            (adapter.get("r"), adapter.get("lora_alpha")) != (32, 64) or
            adapter.get("target_modules") != ["q_proj", "v_proj"] or
            Path(adapter.get("base_model_name_or_path", "")).resolve() != base or
            state.get("base_model") != model or
            state.get("policy_version") != args.policy_version or
            state.get("adapter_sha256") != args.policy_checkpoint or
            manifest.get("tensor_sha256") != args.policy_checkpoint):
        raise ValueError("QAT rank, base, version, or adapter tensor provenance differs")
    def file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    if (manifest.get("safetensors_file_sha256") != file_sha256(directory / "adapter_model.safetensors") or
            state.get("base_sha256") != file_sha256(base / "model.safetensors")):
        raise ValueError("QAT adapter or source checkpoint bytes differ")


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
    parser.add_argument("--force-resume", action="store_true", help="Rerun an existing experiment episode")
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--output-dir", type=Path, help="Isolated directory for this episode's artifacts")
    parser.add_argument("--history-mode", choices=["append", "recent", "summary"],
                        help="Opt-in context-managed mini-SWE requests")
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--tool-timeout-seconds", type=int,
                        help="Per shell command timeout enforced inside the mini-SWE container")
    parser.add_argument("--compaction-threshold", type=int, default=24576)
    parser.add_argument("--summary-max-tokens", type=int, default=2048)
    parser.add_argument("--capture-training-data", action="store_true")
    parser.add_argument("--served-model-alias", help="Agent policy alias on the local vLLM server")
    parser.add_argument("--summary-model-alias", help="Frozen base alias for summary calls")
    parser.add_argument("--policy-version", default="base")
    parser.add_argument("--policy-checkpoint", help="Exact adapter SHA256 for an updated policy")
    parser.add_argument("--server-config", type=Path,
                        help="Archived configuration of the server handling this episode")
    args = parser.parse_args()
    if args.history_mode and args.harness != "mini-swe-agent":
        parser.error("--history-mode currently supports mini-swe-agent only")
    if any(value is not None for value in (args.max_output_tokens, args.temperature,
                                            args.top_p, args.seed, args.max_steps)) and args.harness != "mini-swe-agent":
        parser.error("Sampling and step controls currently support mini-swe-agent only")
    if args.capture_training_data and args.history_mode is None:
        parser.error("--capture-training-data requires --history-mode")
    if args.policy_version != "base":
        if (args.model not in ("gemma-4-31b-it", "gemma-4-31b-it-qat-w4a16-ct") or
                args.harness != "mini-swe-agent" or args.history_mode != "summary"):
            parser.error("Updated policies require BF16 or local QAT Gemma with mini-swe-agent summary history")
        if not args.served_model_alias or args.served_model_alias == args.model:
            parser.error("Updated policies require a distinct --served-model-alias")
        if args.summary_model_alias != args.model:
            parser.error("Updated policies require --summary-model-alias set to the frozen same-model base")
        if not args.policy_checkpoint or not re.fullmatch(r"[0-9a-f]{64}", args.policy_checkpoint):
            parser.error("Updated policies require --policy-checkpoint as adapter SHA256")
        if args.model == "gemma-4-31b-it-qat-w4a16-ct":
            try:
                validate_qat_updated_policy(args)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                parser.error(str(exc))
    if args.max_output_tokens is not None and args.max_output_tokens < 512:
        parser.error("--max-output-tokens must be at least 512")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.tool_timeout_seconds is not None:
        if args.tool_timeout_seconds < 1:
            parser.error("--tool-timeout-seconds must be positive")
        if args.harness != "mini-swe-agent":
            parser.error("--tool-timeout-seconds currently supports mini-swe-agent only")
    if args.summary_max_tokens < 128:
        parser.error("--summary-max-tokens must be at least 128")
    if args.history_mode and args.compaction_threshold >= args.context - args.summary_max_tokens - 256:
        parser.error("--compaction-threshold leaves no summary generation headroom")
    task = load_task(args.instance)
    run_dir = args.output_dir or ROOT / "benchmarks/results" / args.model / args.harness / args.instance
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir / "result.json"
    if output.exists() and not (args.force or args.force_resume):
        cached_complete = False
        try:
            cached = json.loads(output.read_text())
            if cached.get("status") == "complete":
                image_id = grader_image_id()
                if cached.get("grader_version") != GRADER_VERSION or cached.get("grader_image_id") != image_id:
                    cached["verification"] = verify(task, (run_dir / "agent.patch").read_text(), run_dir)
                    cached["grader_version"] = GRADER_VERSION
                    cached["grader_image_id"] = image_id
                    output.write_text(json.dumps(cached, indent=2))
                cached_complete = True
        except (OSError, json.JSONDecodeError):
            pass
        if cached_complete:
            retain_episode(run_dir)
            print(output)
            return
    prior_attempt = preserve_prior_attempt(run_dir)
    for name in ("context_requests.jsonl", "context_events.jsonl", "context_stats.json",
                 "training_calls.jsonl"):
        (run_dir / name).unlink(missing_ok=True)
    server_config_bytes = args.server_config.read_bytes() if args.server_config else None
    if server_config_bytes is not None:
        json.loads(server_config_bytes)
    server_snapshot = run_dir / "server_config.json"
    server_snapshot.unlink(missing_ok=True)
    server_config_sha256 = None
    if server_config_bytes is not None:
        server_snapshot.write_bytes(server_config_bytes)
        server_config_sha256 = hashlib.sha256(server_config_bytes).hexdigest()
    (run_dir / "intervention.json").unlink(missing_ok=True)
    started = time.time()
    harness_ver = harness_version(args.harness)
    model_ver = model_revision(args.model)
    policy_checkpoint = args.policy_checkpoint or model_ver
    served_model_alias = args.served_model_alias or args.model
    summary_model_alias = args.summary_model_alias or args.model
    runner_ver = command(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip()
    record = {
        "status": "running",
        "runner_pid": os.getpid(),
        "instance_id": args.instance,
        "repo": task["repo"],
        "base_commit": task["base_commit"],
        "model": args.model,
        "model_revision": model_ver,
        "policy_base": args.model,
        "policy_version": args.policy_version,
        "policy_checkpoint": policy_checkpoint,
        "served_model_alias": served_model_alias,
        "summary_model_alias": summary_model_alias,
        "harness": args.harness,
        "server_url": args.base_url,
        "anthropic_proxy_url": args.anthropic_url if args.harness == "claude-code" else None,
        "context_window": args.context,
        "server_config_snapshot": server_snapshot.name if args.server_config else None,
        "server_config_sha256": server_config_sha256,
        "requested_reasoning_effort": {"codex": "xhigh", "claude-code": "max",
                                       "pi": "max"}.get(args.harness, "model_server_default"),
        "max_output_tokens_per_call": (args.max_output_tokens or 65536)
        if args.harness in ("mini-swe-agent", "live-swe-agent", "pi") else None,
        "history_mode": args.history_mode,
        "sampling": {"temperature": args.temperature, "top_p": args.top_p, "seed": args.seed},
        "max_steps": args.max_steps,
        "tool_timeout_seconds": args.tool_timeout_seconds,
        "compaction_threshold": args.compaction_threshold if args.history_mode else None,
        "summary_max_tokens": args.summary_max_tokens if args.history_mode == "summary" else None,
        "capture_training_data": args.capture_training_data,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "harness_version": harness_ver,
        "runner_revision": runner_ver,
        "prior_attempt_path": str(prior_attempt) if prior_attempt else None,
        "disabled_harness_tools": ["WebFetch", "WebSearch"] if args.harness == "claude-code" else [],
        "client_model_alias": "claude-opus-5-5" if args.harness == "claude-code" else None,
        "grader_version": GRADER_VERSION,
        "grader_image_id": grader_image_id(),
    }
    record["rollout_id"] = f"{args.instance}/{record['started_at']}"
    output.write_text(json.dumps(record, indent=2))
    workspace = None
    telemetry = None
    try:
        workspace = start_workspace(task, run_dir)
        record["snapshot_head"] = command(["git", "rev-parse", "HEAD"], cwd=workspace).stdout.strip()
        telemetry_upstream = args.anthropic_url if args.harness == "claude-code" else args.base_url
        telemetry_metadata = {
            "run_id": f"{args.model}/{args.harness}/{args.instance}/{record['started_at']}",
            "task_id": args.instance,
            "repo": task["repo"],
            "base_commit": task["base_commit"],
            "snapshot_head": record["snapshot_head"],
            "model": args.model,
            "model_revision": model_ver,
            "policy_version": args.policy_version,
            "policy_checkpoint": policy_checkpoint,
            "served_model_alias": served_model_alias,
            "summary_model_alias": summary_model_alias,
            "harness": args.harness,
            "harness_version": harness_ver,
            "runner_revision": runner_ver,
            "context_window": args.context,
            "server_config_sha256": server_config_sha256,
            "max_output_tokens_per_call": record["max_output_tokens_per_call"],
            "tool_timeout_seconds": args.tool_timeout_seconds,
            "requested_reasoning_effort": record["requested_reasoning_effort"],
            "client_model_alias": record["client_model_alias"],
        }
        telemetry, telemetry_url = start_telemetry_proxy(
            telemetry_upstream, run_dir, telemetry_metadata)
        if args.harness in ("mini-swe-agent", "live-swe-agent"):
            record.update(run_mini(task, args.harness, args.model, f"{telemetry_url}/v1", args.context,
                                   workspace, run_dir, tokenize_base=args.base_url,
                                   history_mode=args.history_mode,
                                   max_output_tokens=args.max_output_tokens,
                                   temperature=args.temperature, top_p=args.top_p,
                                   seed=args.seed, max_steps=args.max_steps,
                                   tool_timeout_seconds=args.tool_timeout_seconds,
                                   compaction_threshold=args.compaction_threshold,
                                   summary_max_tokens=args.summary_max_tokens,
                                   capture_training_data=args.capture_training_data,
                                   rollout_id=record["rollout_id"],
                                   checkpoint_id=policy_checkpoint,
                                   served_model_alias=served_model_alias,
                                   summary_model_alias=summary_model_alias,
                                   policy_version=args.policy_version,
                                   summary_checkpoint_id=model_ver))
            record["usage"] = summarize_usage(run_dir / "trajectory.json")
        else:
            record.update(run_cli(task, args.harness, args.model, telemetry_url,
                                  args.context, workspace, run_dir))
            cli_usage = summarize_cli_usage(run_dir / "events.jsonl", args.harness)
            if args.harness in ("codex", "claude-code"):
                record["usage"] = summarize_telemetry(run_dir / "llm_requests.jsonl") or cli_usage
                record["cli_usage"] = cli_usage
            else:
                record["usage"] = cli_usage
            if record.get("exit_code") and not record["usage"].get("reported_calls"):
                raise RuntimeError("Agent CLI exited before its first successful model call")
        stop_telemetry_proxy(telemetry)
        telemetry = None
        record["model_call_telemetry"] = summarize_telemetry(run_dir / "llm_requests.jsonl")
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
        if telemetry is not None:
            stop_telemetry_proxy(telemetry)
            telemetry = None
        record["model_call_telemetry"] = summarize_telemetry(run_dir / "llm_requests.jsonl")
        record.update(status="error", error_type=type(exc).__name__, error=str(exc))
        context_stats = run_dir / "context_stats.json"
        if context_stats.exists():
            record["context_management"] = json.loads(context_stats.read_text())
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
        if telemetry is not None:
            stop_telemetry_proxy(telemetry)
        if record["status"] == "running":
            record["status"] = "interrupted"
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["elapsed_seconds"] = time.time() - started
        output.write_text(json.dumps(record, indent=2))
        retain_episode(run_dir)
        if record.get("status") == "complete" and workspace and workspace.exists():
            shutil.rmtree(workspace, ignore_errors=True)
        print(output)


if __name__ == "__main__":
    main()
