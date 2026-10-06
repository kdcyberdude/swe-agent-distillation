"""Parent-admitted native OpenScience v11 diagnostic with a fake local model only.

No Docker action occurs without --execute. This never loads a task or verifier.
"""

import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone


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
MODEL = "fake-native-v6"
PROPOSAL_PATH = LAB / "configs/openscience_native_fake_v11_proposal.json"
MARKER_LABEL = "openscience.workstation.invocation"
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
        base_response = {"id": "chatcmpl-native-v6", "created": 1, "model": MODEL}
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


def build_container_command(root: Path, socket_dir: Path, name: str, marker: str) -> list[str]:
    private = root / "private"
    workspace = root / "workspace"
    env = base.isolated_env()
    return ["docker", "run", "--rm", "-d", "--name", name,
            "--label", f"{MARKER_LABEL}={marker}",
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
    plan = {"model": MODEL, "context": 65536, "max_output": 32768, "steps": 3}
    config = base.config_for(plan, "http://127.0.0.1:9000/v1")
    # This is the OpenScience *global* config in the private container home.
    # The upstream Harbor adapter uses this supported setting when the whole
    # task already runs in an isolated container without usable bubblewrap.
    config["sandbox"] = {"enabled": False}
    config_path = private / "config/openscience.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return {"config_sha256": sha256(config_path), "workspace": str(workspace),
            "private": str(private), "model": f"local/{MODEL}"}


def snapshot_sources(root: Path) -> dict:
    """Preserve exact imported lab Python bytes before Docker admission."""
    source_dir = root / "source_snapshot_v11"
    source_dir.mkdir(exist_ok=False)
    sources = (Path(__file__), LAB / "adapters/run_one_openscience_v1.py", RELAY_PATH)
    receipt = {}
    for source in sources:
        target = source_dir / source.name
        shutil.copyfile(source, target)
        digest = sha256(source)
        if sha256(target) != digest:
            raise RuntimeError("Source changed during snapshot")
        receipt[str(source.resolve())] = {"sha256": digest, "snapshot": str(target)}
    if not PROPOSAL_PATH.is_file():
        raise RuntimeError("Frozen proposal is missing")
    proposal_copy = source_dir / PROPOSAL_PATH.name
    shutil.copyfile(PROPOSAL_PATH, proposal_copy)
    if sha256(proposal_copy) != sha256(PROPOSAL_PATH):
        raise RuntimeError("Proposal changed during snapshot")
    receipt[str(PROPOSAL_PATH.resolve())] = {"sha256": sha256(PROPOSAL_PATH),
                                             "snapshot": str(proposal_copy)}
    return receipt


def validate_inspect(inspected: dict, root: Path) -> dict:
    """Compare Docker's actual container config and live mounts to frozen intent."""
    config = inspected.get("Config") or {}
    host = inspected.get("HostConfig") or {}
    if inspected.get("Image") != IMAGE_ID or config.get("Image") != IMAGE:
        raise RuntimeError("Actual container image differs")
    if host.get("NetworkMode") != "none":
        raise RuntimeError("Actual Docker network mode is not none")
    if host.get("Privileged") is not False or host.get("CapAdd") not in (None, []):
        raise RuntimeError("Unexpected Docker privileges")
    if {str(item).lower() for item in (host.get("CapDrop") or [])} != {"all"}:
        raise RuntimeError("Docker capabilities were not all dropped")
    if not any(item in ("no-new-privileges", "no-new-privileges:true")
               for item in (host.get("SecurityOpt") or [])):
        raise RuntimeError("Docker no-new-privileges is absent")
    if (host.get("NanoCpus"), host.get("Memory"), host.get("MemorySwap"),
            host.get("PidsLimit")) != (2_000_000_000, 8 * 1024**3,
                                      8 * 1024**3, 128):
        raise RuntimeError("Docker CPU, RAM, swap, or PID bound differs")
    if host.get("PidMode") not in (None, "") or host.get("IpcMode") == "host":
        raise RuntimeError("Docker host process or IPC namespace is exposed")
    if host.get("Binds") or host.get("Devices") or host.get("DeviceRequests"):
        raise RuntimeError("Unexpected Docker bind or device access")
    environment = config.get("Env") or []
    effective = dict(item.split("=", 1) for item in environment if "=" in item)
    if any(effective.get(key) != value for key, value in base.isolated_env().items()):
        raise RuntimeError("Docker isolated environment differs")
    if any(key in effective for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HF_TOKEN",
                                      "HUGGING_FACE_HUB_TOKEN", "AWS_ACCESS_KEY_ID",
                                      "AWS_SECRET_ACCESS_KEY")):
        raise RuntimeError("Provider or host credential reached Docker environment")
    expected = {
        "/workspace": (root / "workspace", False),
        "/agent_home": (root / "private", False),
        "/bridge_socket": (root / "private/relay", True),
        "/bridge/relay.py": (RELAY_PATH, True),
        "/opt/openscience/openscience": (RUNTIME, True),
    }
    configured = host.get("Mounts") or []
    actual = inspected.get("Mounts") or []
    if len(configured) != len(expected) or len(actual) != len(expected):
        raise RuntimeError("Docker mount count differs")
    for entries, target_key, read_only_key, read_only_truth in (
            (configured, "Target", "ReadOnly", True),
            (actual, "Destination", "RW", False)):
        seen = set()
        for mount in entries:
            target = mount.get(target_key)
            if target not in expected or target in seen or mount.get("Type") != "bind":
                raise RuntimeError("Unexpected Docker mount target or type")
            source, should_be_read_only = expected[target]
            if Path(mount.get("Source", "")).resolve() != source.resolve():
                raise RuntimeError("Docker mount source differs")
            # Docker omits ReadOnly:false for writable HostConfig.Mounts entries.
            # Require an explicit true for read-only mounts, and still compare
            # every live Mounts.RW value independently.
            flag = mount.get(read_only_key, False) if read_only_truth else mount.get(read_only_key)
            if flag is not (should_be_read_only if read_only_truth else not should_be_read_only):
                raise RuntimeError("Docker mount write mode differs")
            seen.add(target)
        if seen != set(expected):
            raise RuntimeError("Docker mount closure differs")
    return {"image_id": inspected["Image"], "network": host["NetworkMode"],
            "mounts": [{"source": str(source.resolve()), "target": target,
                        "read_only": read_only} for target, (source, read_only) in expected.items()],
            "cap_drop": host["CapDrop"], "security_opt": host["SecurityOpt"],
            "memory": host["Memory"], "memory_swap": host["MemorySwap"],
            "nano_cpus": host["NanoCpus"], "pids_limit": host["PidsLimit"]}


def write_json_atomic(path: Path, value: dict) -> None:
    """Persist launch intent and unresolved ownership before external actions."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def require_completed_bash(events_path: Path) -> dict:
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    tools = [event for event in events if event.get("type") == "tool_use"
             and event.get("part", {}).get("tool") == "bash"]
    if len(tools) != 1 or tools[0]["part"].get("state", {}).get("status") != "completed":
        raise RuntimeError("Native bash tool did not complete exactly once")
    return tools[0]


def require_tool_round_trip(seen: list[dict]) -> dict:
    """Ignore auxiliary model calls; require the bash offer before its result."""
    requests = [item for item in seen if item.get("method") == "POST"
                and item.get("path") == "/v1/chat/completions"]
    for index, request in enumerate(requests):
        if request.get("emitted_tool") and "bash" in request.get("tool_names", []):
            if request.get("model") != MODEL or request.get("has_tool_result"):
                raise RuntimeError("Native bash tool offer model/context differs")
            for later_index in range(index + 1, len(requests)):
                later = requests[later_index]
                if later.get("has_tool_result"):
                    if later.get("model") != MODEL:
                        raise RuntimeError("Native tool result model route differs")
                    return {"bash_offer_post_index": index,
                            "tool_result_post_index": later_index}
            raise RuntimeError("Native tool result was not returned after bash offer")
    raise RuntimeError("Native bash tool offer not observed")


def inspect_owned_name(name: str, marker: str, root: Path) -> tuple[str, dict] | None:
    """Return exact owned ID only after name, marker, image and mounts match."""
    result = subprocess.run(["docker", "inspect", name], text=True,
                            capture_output=True, timeout=8, check=False)
    if result.returncode:
        if "No such object" in result.stderr:
            return None
        raise RuntimeError(f"Cannot resolve attempted container: {result.stderr[-500:]}")
    items = json.loads(result.stdout)
    if not isinstance(items, list) or len(items) != 1:
        raise RuntimeError("Ambiguous Docker name inspection")
    inspected = items[0]
    if inspected.get("Name") != "/" + name:
        raise RuntimeError("Inspected container name differs")
    labels = (inspected.get("Config") or {}).get("Labels") or {}
    if labels.get(MARKER_LABEL) != marker:
        raise RuntimeError("Inspected invocation marker differs")
    container_id = inspected.get("Id")
    if not isinstance(container_id, str) or not re.fullmatch(r"[0-9a-f]{64}", container_id):
        raise RuntimeError("Inspected container ID is invalid")
    return container_id, validate_inspect(inspected, root)


def reconcile_attempt(root: Path, receipt: dict, name: str, marker: str,
                      *, launch_confirmed: bool) -> None:
    """Never remove by name; remove only a fully validated exact container ID."""
    try:
        owned = inspect_owned_name(name, marker, root)
        if owned is None:
            receipt["cleanup"]["named_container_absent"] = True
            if not launch_confirmed:
                receipt["unresolved_container"] = {
                    "name": name, "marker": marker,
                    "reason": "ambiguous launch; named container absent at reconciliation; parent must recheck"}
                receipt["status"] = "fail"
            return
        container_id, proof = owned
        receipt["cleanup"]["ownership_proof"] = proof
        try:
            checked(["docker", "rm", "-f", container_id], timeout=20)
            receipt["cleanup"]["container_removed"] = True
            receipt["container_id"] = container_id
        except BaseException as exc:
            receipt["unresolved_container"] = {"name": name, "marker": marker,
                "id": container_id, "reason": f"Exact-ID removal failed: {exc}"}
            receipt["status"] = "fail"
    except BaseException as exc:
        receipt["unresolved_container"] = {"name": name, "marker": marker,
            "reason": f"Ownership inspection failed: {exc}"}
        receipt["status"] = "fail"


def run(root: Path) -> None:
    source_gate()
    prepared = prepare(root)
    source_snapshot = snapshot_sources(root)
    marker = uuid.uuid4().hex
    container_name = f"openscience-native-v11-{os.getpid()}-{marker[:12]}"
    receipt = {"status": "running", "source": {"runtime_sha256": RUNTIME_SHA,
               "v1_sha256": V1_SHA, "relay_sha256": RELAY_SHA, "image_id": IMAGE_ID,
               "vendor_revision": SOURCE_REVISION, "snapshots": source_snapshot}, "prepared": prepared,
               "container_id": None, "attempted_container_name": container_name,
               "invocation_marker": marker, "cleanup": {}}
    write_json_atomic(root / "receipt.json", receipt)
    FakeProvider.seen = []
    fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeProvider)
    fake_thread = threading.Thread(target=fake.serve_forever, daemon=True)
    fake_thread.start()
    host = None
    host_thread = None
    container_id = None
    attempted_launch = False
    launch_confirmed = False
    socket_dir = root / "private/relay"
    socket_path = socket_dir / "model.sock"
    socket_dir_fd = None
    try:
        socket_dir_fd = os.open(socket_dir, os.O_RDONLY | os.O_DIRECTORY)
        bind_path = Path(f"/proc/self/fd/{socket_dir_fd}/model.sock")
        if len(os.fsencode(bind_path)) >= 108:
            raise RuntimeError("Host AF_UNIX bind alias is too long")
        host = relay.serve_host(bind_path, f"http://127.0.0.1:{fake.server_port}")
        if not socket_path.is_socket():
            raise RuntimeError("Host relay socket was not created in private mounted directory")
        host_thread = threading.Thread(target=host.serve_forever, daemon=True)
        host_thread.start()
        uid_gid = f"{os.getuid()}:{os.getgid()}"
        argv = build_container_command(root, socket_dir, container_name, marker)
        attempt = {"status": "launching", "name": container_name, "marker": marker,
                   "image_id": IMAGE_ID, "argv": argv,
                   "started_utc": datetime.now(timezone.utc).isoformat()}
        write_json_atomic(root / "container_attempt.json", attempt)
        attempted_launch = True
        returned_id = checked(argv, timeout=25)
        owned = inspect_owned_name(container_name, marker, root)
        if owned is None:
            raise RuntimeError("Docker run returned but attempted name is absent")
        container_id, proof = owned
        if returned_id != container_id:
            raise RuntimeError("Docker run ID differs from validated named container")
        receipt["container_id"] = container_id
        receipt["docker_inspect"] = proof
        launch_confirmed = True
        write_json_atomic(root / "receipt.json", receipt)
        checked(["docker", "exec", "-u", uid_gid, "-d", container_id,
                 "python", "/bridge/relay.py", "container", "--socket",
                 "/bridge_socket/model.sock"])
        ready = (f"import os; assert (os.getuid(),os.getgid())==({os.getuid()},{os.getgid()}); "
                 "import urllib.request; "
                 "r=urllib.request.urlopen('http://127.0.0.1:9000/v1/models',timeout=2); "
                 "assert r.status==200 and b'fake-native-v6' in r.read()")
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
        receipt["guest_uid_gid"] = uid_gid
        writable = (f"import os; assert (os.getuid(),os.getgid())==({os.getuid()},{os.getgid()}); "
                    "from pathlib import Path; "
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
        receipt["bash_tool_event"] = require_completed_bash(root / "events.jsonl")
        output = json.loads((root / "workspace/fixture-result.json").read_text())
        receipt["fixture_result"] = output
        if output != {"value": 42}:
            raise RuntimeError("Native bash tool result differs from fixture")
        receipt["tool_round_trip"] = require_tool_round_trip(FakeProvider.seen)
        receipt["status"] = "pass"
    except BaseException as exc:
        receipt["status"] = "fail"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if attempted_launch:
            reconcile_attempt(root, receipt, container_name, marker,
                              launch_confirmed=launch_confirmed)
        if host:
            host.shutdown()
            host.server_close()
            host_thread.join(timeout=3)
            receipt["cleanup"]["host_relay_stopped"] = True
        socket_path.unlink(missing_ok=True)
        receipt["cleanup"]["host_socket_unlinked"] = not socket_path.exists()
        if socket_dir_fd is not None:
            os.close(socket_dir_fd)
            receipt["cleanup"]["socket_dir_fd_closed"] = True
        fake.shutdown()
        fake.server_close()
        fake_thread.join(timeout=3)
        receipt["cleanup"]["fake_server_stopped"] = True
        receipt["fake_model_requests"] = FakeProvider.seen
        write_json_atomic(root / "receipt.json", receipt)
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
