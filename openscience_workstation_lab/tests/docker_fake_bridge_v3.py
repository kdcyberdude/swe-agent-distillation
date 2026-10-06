"""Parent-authorized disposable Docker bridge diagnostic; never runs on import.

This tests the guest UID, mounts, network mode, route gate, SSE, and cleanup
against a fake upstream. It does not invoke a model, task, or OpenScience CLI.
"""

import argparse
import http.server
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time

from openscience_workstation_lab.adapters import openscience_socket_relay_v3 as relay


ROOT = Path(__file__).resolve().parents[2]
RELAY_PATH = ROOT / "openscience_workstation_lab/adapters/openscience_socket_relay_v3.py"
IMAGE = "gemma-swe-sandbox:public"


class FakeModel(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_GET(self):
        self.seen.append(("GET", self.path))
        body = b'{"data":[{"id":"fake"}]}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.seen.append(("POST", self.path, len(body)))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"tool_calls":[')
        self.wfile.flush()
        time.sleep(0.1)
        self.wfile.write(b'{"function":{"name":"bash"}}]}}]}\n\ndata: [DONE]\n\n')
        self.wfile.flush()

    def log_message(self, *_args):
        pass


def checked(argv, timeout=15):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"command failed {argv[:4]}: {result.stderr[-400:]}")
    return result.stdout.strip()


def execute(output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt = {"status": "running", "container_id": None, "network": None,
               "guest_uid_gid": f"{os.getuid()}:{os.getgid()}", "cleanup": {}}
    model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
    model_thread = threading.Thread(target=model.serve_forever, daemon=True)
    model_thread.start()
    host = None
    host_thread = None
    container_id = None
    with tempfile.TemporaryDirectory(prefix="openscience-v3-fake-") as directory:
        socket_dir = Path(directory)
        socket_path = socket_dir / "model.sock"
        try:
            host = relay.serve_host(socket_path, f"http://127.0.0.1:{model.server_port}")
            host_thread = threading.Thread(target=host.serve_forever, daemon=True)
            host_thread.start()
            container_id = checked(["docker", "run", "--rm", "-d",
                "--name", f"openscience-v3-fake-{os.getpid()}", "--network=none",
                "--cpus=2", "--memory=2g", "--memory-swap=2g", "--pids-limit=64",
                "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "--mount", f"type=bind,src={socket_dir},dst=/bridge_socket,readonly",
                "--mount", f"type=bind,src={RELAY_PATH},dst=/bridge/relay.py,readonly",
                IMAGE, "sleep", "120"], timeout=20)
            receipt["container_id"] = container_id
            if len(container_id) != 64:
                raise RuntimeError("Docker did not return full container ID")
            network = checked(["docker", "inspect", "--format", "{{.HostConfig.NetworkMode}}",
                               container_id])
            receipt["network"] = network
            if network != "none":
                raise RuntimeError("Docker network is not none")
            mounts = json.loads(checked(["docker", "inspect", "--format",
                "{{json .HostConfig.Mounts}}", container_id]))
            destinations = {item["Target"] for item in mounts}
            receipt["mount_destinations"] = sorted(destinations)
            if destinations != {"/bridge_socket", "/bridge/relay.py"}:
                raise RuntimeError("Unexpected guest mounts")
            checked(["docker", "exec", "-u", receipt["guest_uid_gid"], "-d", container_id,
                     "python", "/bridge/relay.py", "container", "--socket",
                     "/bridge_socket/model.sock"])
            probe = """import urllib.request
import urllib.error
u = 'http://127.0.0.1:9000'
r = urllib.request.urlopen(u + '/v1/models', timeout=3)
assert r.status == 200 and b'fake' in r.read()
req = urllib.request.Request(u + '/v1/chat/completions', data=b'{}',
    headers={'Content-Type': 'application/json'})
s = urllib.request.urlopen(req, timeout=3).read()
assert b'"name":"bash"' in s and b'[DONE]' in s
try:
    urllib.request.urlopen(u + '/v1/admin', timeout=3)
except urllib.error.HTTPError as exc:
    assert exc.code == 403
else:
    raise AssertionError('admin route escaped gate')
"""
            deadline = time.monotonic() + 10
            while True:
                result = subprocess.run(["docker", "exec", "-u", receipt["guest_uid_gid"],
                    container_id, "python", "-c", probe], text=True,
                    capture_output=True, timeout=10, check=False)
                if result.returncode == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Guest probe failed: {result.stderr[-700:]}")
                time.sleep(0.25)
            receipt["guest_probe"] = "models, streamed chat tool call, admin 403 passed"
            receipt["fake_upstream_seen"] = FakeModel.seen
            if any(path == "/v1/admin" for _method, path, *_rest in FakeModel.seen):
                raise RuntimeError("Denied route reached upstream")
            receipt["status"] = "pass"
        except BaseException as exc:
            receipt["status"] = "fail"
            receipt["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if container_id:
                try:
                    checked(["docker", "rm", "-f", container_id], timeout=15)
                    receipt["cleanup"]["container_removed"] = True
                except BaseException as exc:
                    receipt["cleanup"]["container_remove_error"] = str(exc)
                    receipt["status"] = "fail"
            if host:
                host.shutdown()
                host.server_close()
                host_thread.join(timeout=3)
                receipt["cleanup"]["host_relay_stopped"] = True
            model.shutdown()
            model.server_close()
            model_thread.join(timeout=3)
            receipt["cleanup"]["fake_model_stopped"] = True
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    if receipt["status"] != "pass":
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        raise SystemExit("Diagnostic requires parent-owned --execute; no Docker action taken")
    execute(args.output)


if __name__ == "__main__":
    main()
