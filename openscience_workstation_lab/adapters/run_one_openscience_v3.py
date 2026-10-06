"""Versioned OpenScience private transport with route gate and guest bridge readiness.

The CLI remains dry-run only. A parent-owned launcher must admit any Docker task.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import run_one_openscience_v1 as base
import run_one_openscience_v2 as v2
import openscience_socket_relay_v3 as relay


LAB = base.LAB
ROOT = base.ROOT
RELAY_PATH = LAB / "adapters/openscience_socket_relay_v3.py"
TELEMETRY_SHA256 = "09c42a5f228862d24764ad2d16f12b25844cf5bc2b781f90410caa6c0eac8679"


def source_gate() -> None:
    v2.source_gate()
    if base.sha256(ROOT / "benchmarks/telemetry_proxy.py") != TELEMETRY_SHA256:
        raise RuntimeError("Telemetry proxy source drift")
    if not RELAY_PATH.is_file():
        raise RuntimeError("Versioned relay missing")


def guest_ready(container_id: str, *, uid: int, gid: int, timeout: float = 10) -> dict:
    """Prove guest TCP -> mounted UDS -> gated host -> model list before CLI."""
    code = ("import urllib.request; "
            "r=urllib.request.urlopen('http://127.0.0.1:9000/v1/models',timeout=2); "
            "assert r.status==200; assert len(r.read(1048577))<=1048576")
    argv = ["docker", "exec", "-u", f"{uid}:{gid}", container_id, "python", "-c", code]
    deadline = time.monotonic() + timeout
    attempts = 0
    last_error = ""
    while time.monotonic() < deadline:
        attempts += 1
        try:
            result = subprocess.run(argv, text=True, capture_output=True, timeout=3, check=False)
            if result.returncode == 0:
                return {"ready": True, "attempts": attempts,
                        "guest_bridge_user": f"{uid}:{gid}", "route": "GET /v1/models"}
            last_error = result.stderr[-500:]
        except subprocess.TimeoutExpired:
            last_error = "guest readiness request timed out"
        time.sleep(min(0.25, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"Guest bridge not ready after {attempts} attempts: {last_error}")


class DockerTransport(v2.DockerTransport):
    def run(self, *, workspace: Path, task: dict, plan: dict, config_path: Path,
            telemetry_url: str, prompt: str) -> dict:
        args = v2.checked_docker_args(self.harness, workspace)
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
                   "--mount", f"type=bind,src={v2.RUNTIME},dst=/opt/openscience/openscience,readonly",
                   "--mount", f"type=bind,src={RELAY_PATH},dst=/bridge/relay.py,readonly",
                   *[item for key, value in base.isolated_env().items() for item in ("--env", f"{key}={value}")],
                   "-w", "/workspace", self.harness.IMAGE, "sleep", "365d"]
        self.container_id = v2.checked_command(command).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{64}", self.container_id):
            raise RuntimeError("Docker returned no full container ID")
        inspect = v2.checked_command(["docker", "inspect", "--format",
                                      "{{.HostConfig.NetworkMode}}", self.container_id])
        self.cleanup["inspected_network_mode"] = inspect.stdout.strip()
        if inspect.stdout.strip() != "none":
            raise RuntimeError("Actual Docker network mode is not none")
        v2.bounded_bootstrap(self.harness, self.container_id, task, self.out / "sandbox_setup.log")
        head = v2.checked_command(["docker", "exec", "-w", "/workspace", self.container_id,
                                   "git", "rev-parse", "HEAD"]).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            raise RuntimeError("No committed post-bootstrap baseline HEAD")
        self.cleanup["post_bootstrap_head"] = head
        uid, gid = os.getuid(), os.getgid()
        v2.checked_command(["docker", "exec", "-u", f"{uid}:{gid}", "-d", self.container_id,
                            "python", "/bridge/relay.py", "container", "--socket",
                            "/bridge_socket/model.sock"])
        self.cleanup["bridge_readiness"] = guest_ready(self.container_id, uid=uid, gid=gid)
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
                    "inspected_network_mode": inspect.stdout.strip(),
                    "bridge_readiness": self.cleanup["bridge_readiness"]}
        except subprocess.TimeoutExpired as exc:
            (self.out / "events.jsonl").write_bytes(exc.stdout or b"")
            (self.out / "cli_stderr.log").write_bytes(exc.stderr or b"")
            raise TimeoutError("OpenScience outer agent deadline exceeded") from exc


def run_episode(plan: dict, task: dict, harness=None) -> dict:
    """Parent-owned launcher entrypoint; v2 keeps verifier after container cleanup."""
    source_gate()
    harness = harness or base.harness_module()
    return v2.run_episode(plan, task, harness=harness,
                          transport=DockerTransport(harness, Path(plan["output_dir"])))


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
        raise SystemExit("Parent admission and Docker diagnostic required; v3 CLI is dry-run only")
    print(json.dumps({"plan": plan, "transport": "network-none-gated-uds-v3",
                      "runtime_sha256": v2.RUNTIME_SHA256,
                      "runner_sha256": v2.RUNNER_SHA256,
                      "telemetry_sha256": TELEMETRY_SHA256,
                      "relay_sha256": base.sha256(RELAY_PATH)}, indent=2))


if __name__ == "__main__":
    main()
