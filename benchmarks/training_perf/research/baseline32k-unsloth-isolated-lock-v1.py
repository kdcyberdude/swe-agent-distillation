"""Resolve the pinned reference stack from metadata only; never install or fetch wheels."""
import base64
import hashlib
import gzip
import http.server
import json
import os
import pathlib
import re
import resource
import signal
import subprocess
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
PREFIX = "baseline32k-unsloth-isolated-lock-v1"
ATTEMPT = "attempt3"
WORK = ROOT / "benchmarks/results/training_perf" / (PREFIX + "-" + ATTEMPT)
PREP = HERE / "baseline32k-unsloth-compatibility-screen-PREP-v1.json"
LIMIT = 16 * 1024**2


def main():
    resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
    os.sched_setaffinity(0, {44})
    start = time.monotonic()
    prep = json.loads(PREP.read_text())
    WORK.mkdir(exist_ok=False)
    pins = prep["dependency_policy"]["top_level_candidate_pins"]
    input_path = HERE / (PREFIX + ".in")
    input_text = "".join(name.replace("_", "-") + "==" + version + "\n" for name, version in pins.items())
    if input_path.exists():
        assert input_path.read_text() == input_text
    else:
        input_path.write_text(input_text)
    output = HERE / (PREFIX + ".requirements.lock.txt")
    assert not output.exists()
    events = []
    total = 0

    class MetadataOnly(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            nonlocal total
            try:
                path = urllib.parse.urlsplit(self.path).path
                if path.startswith("/simple/"):
                    package = path.split("/")[2]
                    assert re.fullmatch(r"[a-zA-Z0-9_.-]+", package)
                    source = ("https://download.pytorch.org/whl/cu130/" if package in {"torch", "torchvision"} else "https://pypi.org/simple/") + package + "/"
                elif path.startswith("/artifact/") and path.endswith(".whl.metadata"):
                    encoded = path.split("/")[2]
                    source = base64.urlsafe_b64decode(encoded.encode()).decode() + ".metadata"
                    host = urllib.parse.urlsplit(source).hostname
                    assert host in {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
                else:
                    events.append({"rejected_payload_or_route": self.path})
                    self.send_error(403, "Wheel/source payloads are not authorized")
                    return
                request = urllib.request.Request(source, headers={"Accept": "application/vnd.pypi.simple.v1+json" if source.startswith("https://pypi.org/simple/") else "text/html", "Accept-Encoding": "gzip", "User-Agent": "gemma-swe-metadata-lock"})
                with urllib.request.urlopen(request, timeout=10) as response:
                    body = bytearray()
                    while True:
                        if total >= LIMIT:
                            raise RuntimeError("16MiB metadata byte limit reached")
                        chunk = response.read(min(65536, LIMIT - total))
                        if not chunk:
                            break
                        total += len(chunk)
                        body.extend(chunk)
                    media = response.headers.get_content_type()
                    resolved = response.url
                    encoding = response.headers.get("Content-Encoding", "")
                body = bytes(body)
                wire_bytes = len(body)
                if encoding == "gzip":
                    body = gzip.decompress(body)
                events.append({"source": source, "resolved": resolved, "bytes": len(body), "wire_bytes": wire_bytes, "content_encoding": encoding, "sha256": hashlib.sha256(body).hexdigest()})
                if path.startswith("/simple/"):
                    def rewrite(match):
                        original = urllib.parse.urljoin(source, match.group(1))
                        parsed = urllib.parse.urlsplit(original)
                        fragment = parsed.fragment
                        original = urllib.parse.urlunsplit(parsed._replace(fragment=""))
                        encoded = base64.urlsafe_b64encode(original.encode()).decode()
                        local = base + "/artifact/" + encoded + "/" + pathlib.PurePosixPath(parsed.path).name
                        return 'href="' + local + ("#" + fragment if fragment else "") + '"'
                    if source.startswith("https://pypi.org/simple/"):
                        index = json.loads(body)
                        for file in index["files"]:
                            original = file["url"]
                            parsed = urllib.parse.urlsplit(original)
                            encoded = base64.urlsafe_b64encode(original.encode()).decode()
                            file["url"] = base + "/artifact/" + encoded + "/" + pathlib.PurePosixPath(parsed.path).name
                        body = json.dumps(index).encode()
                    else:
                        body = re.sub(r'href="([^"]+)"', rewrite, body.decode()).encode()
                self.send_response(200)
                self.send_header("Content-Type", media)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                events.append({"request": self.path, "failure": repr(exc), "network_bytes_so_far": total})
                self.send_error(502, "Metadata fetch failed")

    server = http.server.HTTPServer(("127.0.0.1", 0), MetadataOnly)
    server.timeout = 0.25
    base = "http://127.0.0.1:" + str(server.server_address[1])
    command = ["/home/kd/.local/bin/uv", "pip", "compile", str(input_path), "--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28", "--generate-hashes", "--only-binary", ":all:", "--no-sources", "--no-python-downloads", "--default-index", base + "/simple", "--exclude-newer", prep["created_utc"], "--cache-dir", str(WORK / "uv-cache"), "--output-file", str(output)]
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("UV_") or key in {"VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"}:
            env.pop(key)
    env.update(UV_NO_CONFIG="1", UV_HTTP_TIMEOUT="10", UV_HTTP_RETRIES="0", UV_CONCURRENT_DOWNLOADS="1", UV_CONCURRENT_BUILDS="1", RAYON_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", UV_PYTHON_DOWNLOADS="never")
    stdout = HERE / (PREFIX + "-" + ATTEMPT + ".stdout.txt")
    stderr = HERE / (PREFIX + "-" + ATTEMPT + ".stderr.txt")
    with stdout.open("x") as out, stderr.open("x") as err:
        child = subprocess.Popen(command, cwd=WORK, env=env, stdout=out, stderr=err, start_new_session=True)
        while child.poll() is None and time.monotonic() - start < 170:
            server.handle_request()
            if total >= LIMIT or sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file()) > 64 * 1024**2:
                break
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
    server.server_close()
    result = {"schema": PREFIX, "attempt": ATTEMPT, "source_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(), "retained_initial_failure": str(HERE / (PREFIX + "-attempt0.json")), "created_from_PREP": {"path": str(PREP), "sha256": hashlib.sha256(PREP.read_bytes()).hexdigest()}, "executed": True, "installed": False, "GPU_dispatch": False, "runtime_compatible": None, "context32768_ready": False, "command": command, "exit_code": child.returncode, "seconds": time.monotonic() - start, "limits": {"CPU": [44], "threads": 1, "RAM_MiB": 1024, "wall_seconds": 180, "metadata_network_bytes": LIMIT, "workdir_bytes": 64 * 1024**2}, "actual_metadata_network_bytes": total, "events": events, "workdir": str(WORK), "workdir_bytes": sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file()), "input": {"path": str(input_path), "sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()}, "stdout": str(stdout), "stderr": str(stderr), "lock": None, "wheel_payload_bytes": 0, "model_payload_bytes": 0, "dataset_payload_bytes": 0, "framework_imports": 0, "note": "Loopback index forwards only official PyPI/cu130 indexes and core metadata. Raw wheel/source routes are rejected before any upstream payload fetch. Torch/TV direct URLs were converted to exact equivalent version pins against their official cu130 index; all other input pins are unchanged. Source packages are never executed."}
    if output.exists():
        result["lock"] = {"path": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "bytes": output.stat().st_size}
    (HERE / (PREFIX + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ["exit_code", "seconds", "actual_metadata_network_bytes", "workdir_bytes", "lock"]}))


if __name__ == "__main__":
    main()
