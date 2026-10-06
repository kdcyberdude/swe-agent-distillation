"""Bounded OpenScience transport over a private UDS; no Docker action in dry-run."""

from __future__ import annotations

import argparse
import json
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import run_one_openscience_v1 as base
import openscience_socket_relay_v2 as relay


LAB = base.LAB
ROOT = base.ROOT
RUNTIME_SHA256 = "892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab"
RUNNER_SHA256 = "83e442a4b69f0fd3a6e71c87d89d1321b26d5da3ab3eb3681f67a281e41d4863"
V1_SHA256 = "404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805"
RELAY_SHA256 = "834437a1153062f8cf92f3afdc18dca0fdd1305886ec46d8a811898e42d0216f"
RUNTIME = LAB / "runtime/node_modules/@synsci/openscience-linux-x64/bin/openscience"


def source_gate() -> None:
    for path, expected in ((RUNTIME, RUNTIME_SHA256),
                           (ROOT / "benchmarks/run_one.py", RUNNER_SHA256),
                           (LAB / "adapters/run_one_openscience_v1.py", V1_SHA256),
                           (LAB / "adapters/openscience_socket_relay_v2.py", RELAY_SHA256)):
        if base.sha256(path) != expected:
            raise RuntimeError(f"Source drift: {path}")


def checked_docker_args(harness, workspace: Path) -> list[str]:
    args = harness.docker_args(workspace, network="none")
    mounts = [args[i + 1] for i, value in enumerate(args[:-1]) if value == "--mount"]
    allowed = {f"type=bind,src={workspace},dst=/workspace",
               f"type=bind,src={ROOT / 'data/sandbox/setup.py'},dst=/sandbox/setup.py,readonly",
               f"type=bind,src={ROOT / 'benchmarks/pin_fastapi.py'},dst=/sandbox/pin_fastapi.py,readonly"}
    if "--network=none" not in args or set(mounts) != allowed or len(mounts) != 3:
        raise RuntimeError("Shared Docker mount/network contract drift")
    return args


def checked_command(argv: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {argv[:4]} {result.stderr[-1000:]}")
    return result


def bounded_bootstrap(harness, container_id: str, task: dict, log_path: Path) -> None:
    def expired(_signum, _frame):
        raise TimeoutError("2400-second sandbox bootstrap deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 2400)
    try:
        harness.bootstrap(container_id, task["repo"], log_path,
                          created_at=task["created_at"])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def start_telemetry(upstream: str, out: Path, metadata: dict) -> tuple[subprocess.Popen, str]:
    stderr = (out / "telemetry_stderr.log").open("w")
    try:
        process = subprocess.Popen([sys.executable, str(ROOT / "benchmarks/telemetry_proxy.py"),
            "--upstream", upstream, "--output", str(out / "llm_requests.jsonl"),
            "--metadata-json", json.dumps(metadata)], stdout=subprocess.PIPE,
            stderr=stderr, text=True)
    finally:
        stderr.close()
    try:
        ready, _, _ = select.select([process.stdout], [], [], 10)
        port = process.stdout.readline().strip() if ready else ""
        if not port.isdigit() or process.poll() is not None:
            raise RuntimeError("Telemetry proxy did not become ready within 10 seconds")
        return process, f"http://127.0.0.1:{port}"
    except BaseException:
        base.harness_module().stop_telemetry_proxy(process)
        raise


class DockerTransport:
    network_mode = "none"
    container_model_url = "http://127.0.0.1:9000/v1"

    def __init__(self, harness, out: Path):
        self.harness, self.out = harness, out
        self.container_id = None
        self.host_relay = None
        self.relay_thread = None
        self.socket_path = None
        self.cleanup = {}

    def run(self, *, workspace: Path, task: dict, plan: dict, config_path: Path,
            telemetry_url: str, prompt: str) -> dict:
        args = checked_docker_args(self.harness, workspace)
        private = self.out / "private"
        socket_dir = private / "relay"
        socket_dir.mkdir(parents=True)
        socket_path = socket_dir / "model.sock"
        self.socket_path = socket_path
        self.host_relay = relay.serve_host(socket_path, telemetry_url)
        self.relay_thread = threading.Thread(target=self.host_relay.serve_forever,
                                             kwargs={"poll_interval": 0.2}, daemon=True)
        self.relay_thread.start()
        name = f"openscience-{os.getpid()}-{task['instance_id']}"
        command = ["docker", "run", "-d", "--name", name, *args,
                   "--cpus=2", "--pids-limit=256", "--memory=8g", "--memory-swap=8g",
                   "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--mount", f"type=bind,src={private},dst=/agent_home",
                   "--mount", f"type=bind,src={socket_dir},dst=/bridge_socket,readonly",
                   "--mount", f"type=bind,src={RUNTIME},dst=/opt/openscience/openscience,readonly",
                   "--mount", f"type=bind,src={LAB / 'adapters/openscience_socket_relay_v2.py'},dst=/bridge/relay.py,readonly",
                   *[item for key, value in base.isolated_env().items() for item in ("--env", f"{key}={value}")],
                   "-w", "/workspace", self.harness.IMAGE, "sleep", "365d"]
        self.container_id = checked_command(command).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{64}", self.container_id):
            raise RuntimeError("Docker returned no full container ID")
        inspect = checked_command(["docker", "inspect", "--format", "{{.HostConfig.NetworkMode}}", self.container_id])
        self.cleanup["inspected_network_mode"] = inspect.stdout.strip()
        if inspect.stdout.strip() != "none":
            raise RuntimeError("Actual Docker network mode is not none")
        # The existing runner installs offline dependencies and commits baseline.
        bounded_bootstrap(self.harness, self.container_id, task, self.out / "sandbox_setup.log")
        head = checked_command(["docker", "exec", "-w", "/workspace", self.container_id,
                                "git", "rev-parse", "HEAD"]).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            raise RuntimeError("No committed post-bootstrap baseline HEAD")
        self.cleanup["post_bootstrap_head"] = head
        checked_command(["docker", "exec", "-d", self.container_id, "python", "/bridge/relay.py",
                         "container", "--socket", "/bridge_socket/model.sock"])
        argv = ["docker", "exec", "-w", "/workspace", self.container_id,
                *base.cli_argv(plan, prompt)]
        started = time.monotonic()
        try:
            result = subprocess.run(argv, text=True, capture_output=True,
                                    timeout=plan["deadline"] + 30, check=False)
            (self.out / "events.jsonl").write_text(result.stdout)
            (self.out / "cli_stderr.log").write_text(result.stderr)
            return {"exit_code": result.returncode, "post_bootstrap_head": head,
                    "elapsed_seconds": time.monotonic() - started,
                    "inspected_network_mode": inspect.stdout.strip()}
        except subprocess.TimeoutExpired as exc:
            (self.out / "events.jsonl").write_bytes(exc.stdout or b"")
            (self.out / "cli_stderr.log").write_bytes(exc.stderr or b"")
            raise TimeoutError("OpenScience outer agent deadline exceeded") from exc

    def close(self) -> dict:
        error = None
        if self.container_id:
            try:
                checked_command(["docker", "rm", "-f", self.container_id], timeout=30)
                self.cleanup["container_removed"] = True
                self.container_id = None
            except Exception as exc:
                self.cleanup["container_remove_error"] = str(exc)
                error = exc
        if self.host_relay:
            self.host_relay.shutdown()
            self.host_relay.server_close()
            self.relay_thread.join(timeout=3)
            self.host_relay = None
            self.socket_path.unlink(missing_ok=True)
            self.socket_path = None
            self.cleanup["relay_stopped"] = True
        if error:
            raise RuntimeError("Acting container cleanup failed") from error
        return self.cleanup


def run_episode(plan: dict, task: dict, harness=None, transport=None) -> dict:
    """Always close the acting container before exposing the patch to verifier."""
    source_gate()
    harness = harness or base.harness_module()
    out = Path(plan["output_dir"])
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    result = {"status": "running", **plan, "cleanup": {}}
    telemetry = None
    transport = transport or DockerTransport(harness, out)
    started = time.monotonic()
    try:
        workspace = harness.start_workspace(task, out)
        config_dir = out / "private/config"
        config_dir.mkdir(parents=True)
        config_path = config_dir / "openscience.json"
        config_path.write_text(json.dumps(base.config_for(plan, transport.container_model_url), indent=2))
        result["config_sha256"] = base.sha256(config_path)
        shutil.copyfile(plan["server_config_path"], out / "server_config.json")
        telemetry, telemetry_url = start_telemetry(plan["model_endpoint"], out,
            {"task_id": plan["instance_id"], "model": plan["model"],
             "harness": "openscience", "harness_version": base.SOURCE_REVISION,
             "server_config_sha256": plan["server_config_sha256"]})
        public_task = {key: task[key] for key in ("instance_id", "repo", "created_at")}
        agent = transport.run(workspace=workspace, task=public_task, plan=plan,
                              config_path=config_path, telemetry_url=telemetry_url,
                              prompt=harness.cli_prompt(task))
        result["agent"] = agent
        result["cleanup"].update(transport.close())
        if agent["exit_code"] != 0:
            raise RuntimeError("OpenScience CLI exited nonzero")
        result["done"] = base.parse_done(out / "events.jsonl")
        patch = harness.collect_patch(workspace)
        (out / "agent.patch").write_text(patch)
        result["patch_sha256"] = base.sha256(out / "agent.patch")
        result["verification"] = harness.verify(task, patch, out)
        result["status"] = "complete"
    except BaseException as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            result["cleanup"].update(transport.close())
        except BaseException as exc:
            result["cleanup"]["transport_error"] = repr(exc)
            result["status"] = "error"
        if telemetry is not None:
            try:
                harness.stop_telemetry_proxy(telemetry)
                result["cleanup"]["telemetry_stopped"] = True
            except BaseException as exc:
                result["cleanup"]["telemetry_error"] = repr(exc)
                result["status"] = "error"
        if (out / "llm_requests.jsonl").exists():
            try:
                result["telemetry"] = harness.summarize_telemetry(out / "llm_requests.jsonl")
            except BaseException as exc:
                result["cleanup"]["telemetry_summary_error"] = repr(exc)
                result["status"] = "error"
        result["elapsed_seconds"] = time.monotonic() - started
        (out / "result.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("instance", "model", "base-url", "runtime", "runtime-sha256",
                 "server-config", "output-dir"):
        parser.add_argument(f"--{name}", required=True,
                            type=Path if name in ("runtime", "server-config", "output-dir") else str)
    parser.add_argument("--context", type=int, default=262144)
    parser.add_argument("--max-output", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--deadline", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source_gate()
    plan = base.plan_episode(args)
    if args.execute:
        raise SystemExit("Real Docker task episode requires parent lease/admission; v2 CLI is dry-run only")
    print(json.dumps({"plan": plan, "transport": "network-none-uds-v2",
                      "runtime_sha256": RUNTIME_SHA256, "runner_sha256": RUNNER_SHA256}, indent=2))


if __name__ == "__main__":
    main()
