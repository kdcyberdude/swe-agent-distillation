"""One bounded natural token from the frozen task #5 first prompt.

The parent starts this only after admitting the isolated V2 server. This actor
never starts a server, Docker environment, or a second request on failure.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import time
import urllib.error
import urllib.request

from vllm30_v2_capture_tap_v2 import bind_captured_completion


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/VLLM30V2NATURAL17"
ARCHIVE = LAB / "experiments/APV3FIRST5090ZERO0/capture"
SOURCE_SHA = "a254863710f1acd276d60d715bff8198a1ba315ce22ae00951ff2e0d061f8dcf"
INPUT_MANIFEST_SHA = "51167e8f532a263a377768184b10f5d40c5db3474c56981ed0eb26ad251e444a"
PROMPT_SHA = "73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e"
BASE = "http://127.0.0.1:8023/v1"
TOKENIZE_URL = "http://127.0.0.1:8023/tokenize"
SERVER_UNIT = "grpo-lab-vllm30v2natural17.service"
ACTOR_UNIT = "grpo-lab-vllm30v2natural17-actor.service"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def frozen_requests() -> tuple[dict, dict, list[int]]:
    source = (ARCHIVE / "action.request.body").read_bytes()
    manifest_raw = (ARCHIVE / "input_manifest.json").read_bytes()
    if digest(source) != SOURCE_SHA or digest(manifest_raw) != INPUT_MANIFEST_SHA:
        raise ValueError("frozen task-5 first-call input changed")
    request = json.loads(source)
    manifest = json.loads(manifest_raw)
    ids = manifest["prompt_token_ids"]
    if (request.get("max_tokens") != 1024 or request.get("model") !=
            "gemma-4-31b-it-qat-w4a16-ct" or request.get("n") != 1 or
            request.get("stream") is not False or request.get("logprobs") is not True or
            len(ids) != 1302 or digest(json.dumps(ids, separators=(",", ":")).encode()) != PROMPT_SHA):
        raise ValueError("frozen first-call contract differs")
    tokenize = {name: request[name] for name in ("model", "messages", "tools")}
    if tokenize != json.loads((ARCHIVE / "tokenize.request.body").read_bytes()):
        raise ValueError("frozen tokenize body differs")
    # The archived first action used 1,024 as its per-call diagnostic cap.
    natural = dict(request)
    return tokenize, natural, ids


def create(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _properties(unit: str) -> dict[str, str]:
    raw = subprocess.check_output([
        "systemctl", "--user", "show", unit, "-p", "ActiveState",
        "-p", "ControlGroup", "-p", "InvocationID", "-p", "MainPID",
    ], text=True, timeout=5)
    return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)


def actor_start_guard(*, admission: dict, server: dict, actor: dict,
                      server_start_ticks: int, actor_pid: int,
                      actor_cgroup_lines: list[str], monotonic_now: float) -> dict:
    """Check the actual actor process before it sends its first HTTP request."""
    server_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                     f"user@{os.getuid()}.service/app.slice/{SERVER_UNIT}")
    actor_cgroup = (f"/user.slice/user-{os.getuid()}.slice/"
                    f"user@{os.getuid()}.service/app.slice/{ACTOR_UNIT}")
    elapsed = monotonic_now - server_start_ticks / os.sysconf("SC_CLK_TCK")
    if (admission.get("status") != "pre_actor_admitted" or
            admission.get("experiment_id") != "VLLM30V2NATURAL17" or
            admission.get("server_invocation_id") != server.get("InvocationID") or
            admission.get("server_main_pid") != int(server.get("MainPID", "0")) or
            admission.get("server_main_start_ticks") != server_start_ticks or
            server.get("ActiveState") != "active" or
            server.get("ControlGroup") != server_cgroup or
            actor.get("ActiveState") != "active" or
            not actor.get("InvocationID") or
            actor.get("ControlGroup") != actor_cgroup or
            int(actor.get("MainPID", "0")) != actor_pid or
            not any(line == f"0::{actor_cgroup}" or line.startswith(f"0::{actor_cgroup}/")
                    for line in actor_cgroup_lines) or
            not 0 <= admission.get("elapsed_server_seconds", -1) <= elapsed <= 500):
        raise ValueError("NATURAL17 actor start exceeds deadline or identity differs")
    return {"schema_version": 1, "event": "actor_started_before_500s",
            "experiment_id": "VLLM30V2NATURAL17", "unit": ACTOR_UNIT,
            "actor_pid": actor_pid, "actor_invocation_id": actor.get("InvocationID"),
            "server_unit": SERVER_UNIT, "server_invocation_id": server["InvocationID"],
            "server_main_pid": int(server["MainPID"]),
            "server_main_start_ticks": server_start_ticks,
            "elapsed_server_seconds": elapsed}


def _start_before_request() -> None:
    admission_path = OUT / "actor_admission.json"
    info = admission_path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o600):
        raise ValueError("NATURAL17 actor admission receipt is not private")
    admission_raw = admission_path.read_bytes()
    admission = json.loads(admission_raw)
    if (admission.get("actor_control_plan_sha256") !=
            digest((OUT / "actor_control_plan.json").read_bytes())):
        raise ValueError("NATURAL17 actor plan differs from admission")
    server = _properties(SERVER_UNIT)
    actor = _properties(ACTOR_UNIT)
    main_pid = int(server.get("MainPID", "0"))
    stat_raw = (Path("/proc") / str(main_pid) / "stat").read_text()
    ticks = int(stat_raw.rsplit(") ", 1)[1].split()[19])
    row = actor_start_guard(
        admission=admission, server=server, actor=actor,
        server_start_ticks=ticks, actor_pid=os.getpid(),
        actor_cgroup_lines=Path("/proc/self/cgroup").read_text().splitlines(),
        monotonic_now=time.monotonic())
    row["actor_admission_sha256"] = digest(admission_raw)
    create(OUT / "actor_start.json", compact(row) + b"\n")


def request_url(endpoint: str) -> str:
    if endpoint == "/tokenize":
        return TOKENIZE_URL
    if endpoint == "/chat/completions":
        return BASE + endpoint
    raise ValueError(f"unsupported actor endpoint: {endpoint}")


def post(endpoint: str, body: dict, prefix: str) -> tuple[int, dict]:
    request_raw = compact(body)
    create(OUT / f"{prefix}.request.body", request_raw)
    req = urllib.request.Request(request_url(endpoint), data=request_raw,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        response = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        status = response.status
        raw = response.read(8 * 1024 * 1024 + 1)
        headers = dict(response.headers.items())
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("HTTP response exceeded receipt bound")
    create(OUT / f"{prefix}.response.body", raw)
    create(OUT / f"{prefix}.http.json", compact({"status": status, "headers": headers,
                                                   "request_sha256": digest(request_raw),
                                                   "response_sha256": digest(raw)}))
    if status != 200:
        raise ValueError(f"{prefix} HTTP status {status}")
    return status, json.loads(raw)


def require_complete_action(result: dict, response: dict) -> None:
    choices = response.get("choices", [])
    message = choices[0].get("message", {}) if len(choices) == 1 else {}
    calls = message.get("tool_calls")
    if (result.get("http_finish_reason") != "tool_calls" or
            result.get("finish_reason") != "stop" or
            (choices[0].get("finish_reason") if len(choices) == 1 else None) != "tool_calls" or
            not isinstance(calls, list) or len(calls) != 1 or
            calls[0].get("function", {}).get("name") != "bash"):
        raise ValueError("complete single bash action required; length/truncation fails")
    try:
        arguments = json.loads(calls[0]["function"]["arguments"])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError("bash arguments are not JSON") from error
    if (not isinstance(arguments, dict) or
            not isinstance(arguments.get("command"), str) or
            not arguments["command"].strip()):
        raise ValueError("bash command missing")


def join(body: dict, response: dict, status: int) -> dict:
    capture = OUT / "capture"
    workers = list(capture.glob("worker-*.json"))
    terminals = list(capture.glob("terminal-*.json"))
    if not workers or len(workers) > 1024 or len(terminals) != 1:
        raise ValueError("bounded complete worker sequence and one terminal required")
    steps = [json.loads(path.read_bytes()) for path in workers]
    if (any(type(step.get("position")) is not int for step in steps) or
            sorted(step["position"] for step in steps) != list(range(len(steps))) or
            any(step.get("prompt_sha256") != PROMPT_SHA or step.get("pid") is None
                for step in steps)):
        raise ValueError("worker positions or frozen prompt differ")
    steps.sort(key=lambda step: step["position"])
    workers.sort(key=lambda path: json.loads(path.read_bytes())["position"])
    terminal = json.loads(terminals[0].read_bytes())
    if terminal.get("pid") is None:
        raise ValueError("worker/native PID missing")
    result = bind_captured_completion(steps=steps, terminal=terminal,
                                      request_body=body, response=response,
                                      http_status=status)
    require_complete_action(result, response)
    return {"result": result, "worker_files": [path.name for path in workers],
            "worker_sha256": [digest(path.read_bytes()) for path in workers],
            "terminal_file": terminals[0].name,
            "terminal_sha256": digest(terminals[0].read_bytes())}


def main() -> None:
    if not OUT.is_dir() or not (OUT / "capture").is_dir():
        raise RuntimeError("parent-owned private experiment directory missing")
    _start_before_request()
    tokenize, natural, expected_ids = frozen_requests()
    _, tokenized = post("/tokenize", tokenize, "tokenize")
    observed = tokenized.get("tokens")
    if observed != expected_ids or tokenized.get("count") != 1302:
        raise ValueError("live tokenizer differs from frozen 1302 IDs")
    status, response = post("/chat/completions", natural, "action")
    result = join(natural, response, status)
    create(OUT / "natural_join.json", compact(result) + b"\n")
    print(json.dumps({"status": "joined", "tokens": result["result"]["generated_token_ids"]}),
          flush=True)


if __name__ == "__main__":
    main()
