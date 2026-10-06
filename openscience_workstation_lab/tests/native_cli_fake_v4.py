"""Parent-admitted native OpenScience diagnostic with a fake local model only.

No Docker action occurs without --execute. This never loads a task or verifier.
"""

import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time


LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
sys.path.insert(0, str(LAB / "adapters"))
import run_one_openscience_v1 as base  # noqa: E402
import openscience_socket_relay_v3 as relay  # noqa: E402


IMAGE = "gemma-swe-sandbox:public"
IMAGE_ID = "sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a"
RUNTIME = LAB / "runtime/node_modules/@synsci/openscience-linux-x64/bin/openscience"
RUNTIME_SHA = "892a0e4b43ea39ff4dadca6defa4064f7c9de68472558f1acaf4da490e88ccab"
V1_SHA = "404cd2f607aa35f4b6a515e44cd44677e25334c23002b5d0566d23d15fa19805"
RELAY_PATH = LAB / "adapters/openscience_socket_relay_v3.py"
RELAY_SHA = "d22059b685b59facfb8d2ab3db641ae8000f7cdbcd3df60060fce86340c84266"
SOURCE_REVISION = "f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58"
MODEL = "fake-native-v4"
PROMPT = "Use bash to read fixture-input.json and calculate a times b. Save fixture-result.json, then finish."
TOOL_COMMAND = ("python -c " + shlex.quote(
    "import json,pathlib; p=pathlib.Path('fixture-input.json'); "
    "d=json.loads(p.read_text()); "
    "pathlib.Path('fixture-result.json').write_text(json.dumps({'value':d['a']*d['b']})); "
    "print(d['a']*d['b'])"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_gate() -> None:
    for path, expected in ((RUNTIME, RUNTIME_SHA),
                           (LAB / "adapters/run_one_openscience_v1.py", V1_SHA),
                           (RELAY_PATH, RELAY_SHA)):
        if sha256(path) != expected:
            raise RuntimeError(f"Source drift: {path}")
    revision = checked(["git", "rev-parse", "HEAD"], cwd=LAB / "vendor/openscience")
    if revision != SOURCE_REVISION:
        raise RuntimeError("OpenScience source revision drift")
    image_id = checked(["docker", "image", "inspect", IMAGE, "--format", "{{.Id}}"])
    if image_id != IMAGE_ID:
        raise RuntimeError("Sandbox image ID drift")


def checked(argv: list[str], *, timeout: int = 15, cwd: Path | None = None) -> str:
    result = subprocess.run(argv, cwd=cwd, text=True, capture_output=True,
                            timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed {argv[:4]}: {result.stderr[-500:]}")
    return result.stdout.strip()


class FakeProvider(http.server.BaseHTTPRequestHandler):
    seen: list[dict] = []

    def do_GET(self):
        self.seen.append({"method": "GET", "path": self.path})
        if self.path != "/v1/models":
            self.send_error(404)
            return
        self.reply({"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        names = [item.get("function", {}).get("name") for item in body.get("tools", [])]
        has_result = any(item.get("role") == "tool" for item in body.get("messages", []))
        use_tool = "bash" in names and not has_result
        self.seen.append({"method": "POST", "path": self.path, "model": body.get("model"),
                          "stream": body.get("stream"), "tool_names": names,
                          "has_tool_result": has_result, "emitted_tool": use_tool})
        message = {"role": "assistant", "content": "Native fake diagnostic completed."}
        if use_tool:
            message = {"role": "assistant", "tool_calls": [{"id": "call_native_v4", "index": 0,
                "type": "function", "function": {"name": "bash", "arguments": json.dumps(
                    {"command": TOOL_COMMAND, "description": "Local fixture multiplication"})}}]}
        base_response = {"id": "chatcmpl-native-v4", "created": 1, "model": MODEL}
        usage = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        if body.get("stream"):
            chunks = [
                {**base_response, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": message, "finish_reason": None}]},
                {**base_response, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage},
            ]
            payload = ("".join("data: " + json.dumps(item) + "\n\n" for item in chunks)
                       + "data: [DONE]\n\n").encode()
            kind = "text/event-stream"
        else:
            payload = json.dumps({**base_response, "object": "chat.completion", "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage}).encode()
            kind = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def reply(self, value: dict) -> None:
        payload = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


def build_container_command(root: Path, socket_dir: Path) -> list[str]:
    private = root / "private"
    workspace = root / "workspace"
    env = base.isolated_env()
    return ["docker", "run", "--rm", "-d", "--name", f"openscience-native-v4-{os.getpid()}",
            "--network=none", "--cpus=2", "--memory=8g", "--memory-swap=8g",
            "--pids-limit=128", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--mount", f"type=bind,src={workspace},dst=/workspace",
            "--mount", f"type=bind,src={private},dst=/agent_home",
            "--mount", f"type=bind,src={socket_dir},dst=/bridge_socket,readonly",
            "--mount", f"type=bind,src={RELAY_PATH},dst=/bridge/relay.py,readonly",
            "--mount", f"type=bind,src={RUNTIME},dst=/opt/openscience/openscience,readonly",
            *[item for key, value in env.items() for item in ("--env", f"{key}={value}")],
            "--workdir", "/workspace", IMAGE, "sleep", "150"]


def prepare(root: Path) -> dict:
    if root.exists():
        raise FileExistsError(root)
    workspace = root / "workspace"
    private = root / "private"
    for path in (workspace, private / "config", private / "data", private / "cache",
                 private / "state", private / "relay"):
        path.mkdir(parents=True, exist_ok=True)
    (workspace / "fixture-input.json").write_text('{"a":6,"b":7}\n')
    plan = {"model": MODEL, "context": 8192, "max_output": 1024, "steps": 3}
    config = base.config_for(plan, "http://127.0.0.1:9000/v1")
    config_path = private / "config/openscience.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return {"config_sha256": sha256(config_path), "workspace": str(workspace),
            "private": str(private), "model": f"local/{MODEL}"}


def run(root: Path) -> None:
    source_gate()
    prepared = prepare(root)
    receipt = {"status": "running", "source": {"runtime_sha256": RUNTIME_SHA,
               "v1_sha256": V1_SHA, "relay_sha256": RELAY_SHA, "image_id": IMAGE_ID,
               "vendor_revision": SOURCE_REVISION}, "prepared": prepared,
               "container_id": None, "cleanup": {}}
    FakeProvider.seen = []
    fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider)
    fake_thread = threading.Thread(target=fake.serve_forever, daemon=True)
    fake_thread.start()
    host = None
    host_thread = None
    container_id = None
    socket_dir = root / "private/relay"
    try:
        host = relay.serve_host(socket_dir / "model.sock", f"http://127.0.0.1:{fake.server_port}")
        host_thread = threading.Thread(target=host.serve_forever, daemon=True)
        host_thread.start()
        uid_gid = f"{os.getuid()}:{os.getgid()}"
        container_id = checked(build_container_command(root, socket_dir), timeout=25)
        receipt["container_id"] = container_id
        if len(container_id) != 64:
            raise RuntimeError("Docker returned no full container ID")
        inspect = json.loads(checked(["docker", "inspect", "--format",
            "{{json .HostConfig}}", container_id]))
        receipt["docker_inspect"] = {"network": inspect["NetworkMode"],
            "mounts": [{"source": item["Source"], "target": item["Target"],
                        "read_only": item.get("ReadOnly", False)} for item in inspect["Mounts"]],
            "cap_drop": inspect.get("CapDrop"), "security_opt": inspect.get("SecurityOpt"),
            "memory": inspect.get("Memory"), "memory_swap": inspect.get("MemorySwap"),
            "nano_cpus": inspect.get("NanoCpus"), "pids_limit": inspect.get("PidsLimit")}
        if receipt["docker_inspect"]["network"] != "none":
            raise RuntimeError("Actual Docker network mode is not none")
        targets = {item["target"] for item in receipt["docker_inspect"]["mounts"]}
        if targets != {"/workspace", "/agent_home", "/bridge_socket", "/bridge/relay.py",
                       "/opt/openscience/openscience"}:
            raise RuntimeError("Unexpected Docker mount")
        checked(["docker", "exec", "-u", uid_gid, "-d", container_id,
                 "python", "/bridge/relay.py", "container", "--socket",
                 "/bridge_socket/model.sock"])
        ready = ("import urllib.request; "
                 "r=urllib.request.urlopen('http://127.0.0.1:9000/v1/models',timeout=2); "
                 "assert r.status==200 and b'fake-native-v4' in r.read()")
        deadline = time.monotonic() + 10
        while True:
            result = subprocess.run(["docker", "exec", "-u", uid_gid, container_id,
                "python", "-c", ready], capture_output=True, text=True, timeout=4)
            if result.returncode == 0:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Guest bridge readiness failed: {result.stderr[-500:]}")
            time.sleep(0.25)
        receipt["bridge_ready"] = True
        writable = ("from pathlib import Path; "
                    "[Path(p).joinpath('.write_probe').write_text('ok') "
                    "for p in ('/agent_home/config','/agent_home/data','/agent_home/cache',"
                    "'/agent_home/state','/workspace')]")
        checked(["docker", "exec", "-u", uid_gid, container_id, "python", "-c", writable])
        receipt["guest_writable_dirs"] = ["config", "data", "cache", "state", "workspace"]
        cli = ["docker", "exec", "-u", uid_gid, "-w", "/workspace", container_id,
               *base.cli_argv({"model": MODEL, "deadline": 45}, PROMPT)]
        try:
            result = subprocess.run(cli, capture_output=True, text=True, timeout=60)
            (root / "events.jsonl").write_text(result.stdout)
            (root / "cli_stderr.log").write_text(result.stderr)
            receipt["cli_exit_code"] = result.returncode
        except subprocess.TimeoutExpired as exc:
            (root / "events.jsonl").write_bytes(exc.stdout or b"")
            (root / "cli_stderr.log").write_bytes(exc.stderr or b"")
            raise TimeoutError("Native CLI exceeded 60-second outer deadline") from exc
        receipt["fake_model_requests"] = FakeProvider.seen
        receipt["native_config_path"] = "/agent_home/config/openscience.json"
        if result.returncode:
            raise RuntimeError("Native OpenScience CLI exited nonzero")
        receipt["done"] = base.parse_done(root / "events.jsonl")
        output = json.loads((root / "workspace/fixture-result.json").read_text())
        receipt["fixture_result"] = output
        if output != {"value": 42}:
            raise RuntimeError("Native bash tool result differs from fixture")
        requests = [item for item in FakeProvider.seen if item["method"] == "POST"]
        if not requests or requests[0]["model"] != MODEL or not requests[0]["emitted_tool"]:
            raise RuntimeError("Native model route/tool offer not observed")
        if not any(item["has_tool_result"] for item in requests):
            raise RuntimeError("Native tool result was not returned to fake model")
        receipt["status"] = "pass"
    except BaseException as exc:
        receipt["status"] = "fail"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if container_id:
            try:
                checked(["docker", "rm", "-f", container_id], timeout=20)
                receipt["cleanup"]["container_removed"] = True
            except BaseException as exc:
                receipt["cleanup"]["container_remove_error"] = str(exc)
                receipt["status"] = "fail"
        if host:
            host.shutdown()
            host.server_close()
            host_thread.join(timeout=3)
            receipt["cleanup"]["host_relay_stopped"] = True
        fake.shutdown()
        fake.server_close()
        fake_thread.join(timeout=3)
        receipt["cleanup"]["fake_server_stopped"] = True
        receipt["fake_model_requests"] = FakeProvider.seen
        (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if receipt["status"] != "pass":
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Native diagnostic requires parent-owned --execute; no Docker action taken")
    out = args.output_dir.resolve()
    if LAB not in out.parents:
        raise SystemExit("Output must be under OpenScience lab")
    run(out)


if __name__ == "__main__":
    main()
