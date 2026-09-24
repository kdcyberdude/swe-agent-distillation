"""Forward a local model API while recording per-request token usage."""

from __future__ import annotations

import argparse
import http.client
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


def usage_from_event(event: dict) -> dict | None:
    if event.get("type") == "response.completed":
        return event.get("response", {}).get("usage")
    if "usage" in event:
        return event.get("usage")
    return None


class ProxyHandler(BaseHTTPRequestHandler):
    server: "ProxyServer"
    protocol_version = "HTTP/1.0"

    def do_GET(self) -> None:
        self.forward()

    def do_POST(self) -> None:
        self.forward()

    def forward(self) -> None:
        started = time.time()
        upstream = self.server.upstream
        prefix = upstream.path.rstrip("/")
        target = self.path if self.path.startswith(prefix + "/") else prefix + self.path
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        headers = {
            key: value for key, value in self.headers.items()
            if key.lower() not in {"host", "connection", "content-length", "accept-encoding", "transfer-encoding"}
        }
        headers["Accept-Encoding"] = "identity"
        status = 502
        usage = None
        try:
            connection = http.client.HTTPConnection(upstream.hostname, upstream.port, timeout=86400)
            connection.request(self.command, target, body=body if self.command == "POST" else None,
                               headers=headers)
            response = connection.getresponse()
            status = response.status
            self.send_response(status)
            for key, value in response.getheaders():
                if key.lower() not in {"connection", "content-length", "transfer-encoding", "content-encoding"}:
                    self.send_header(key, value)
            self.end_headers()
            chunks = bytearray()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
                chunks.extend(chunk)
                if b"\n" not in chunks:
                    continue
                lines = chunks.split(b"\n")
                chunks = bytearray(lines.pop())
                for line in lines:
                    if line.startswith(b"data: "):
                        try:
                            usage = usage_from_event(json.loads(line[6:])) or usage
                        except json.JSONDecodeError:
                            pass
                    elif line.startswith(b"{"):
                        try:
                            usage = usage_from_event(json.loads(line)) or usage
                        except json.JSONDecodeError:
                            pass
            if chunks.startswith(b"{"):
                try:
                    usage = usage_from_event(json.loads(chunks)) or usage
                except json.JSONDecodeError:
                    pass
            connection.close()
        except (OSError, http.client.HTTPException) as exc:
            if status == 502:
                payload = json.dumps({"error": str(exc)}).encode()
                try:
                    self.send_response(502)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(payload)
                except OSError:
                    pass
        finally:
            self.close_connection = True
            if self.command == "POST":
                entry = {"path": self.path, "status": status, "elapsed_seconds": time.time() - started,
                         "usage": usage}
                with self.server.log_path.open("a") as log:
                    log.write(json.dumps(entry) + "\n")

    def log_message(self, format: str, *args: object) -> None:
        return


class ProxyServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], upstream: str, log_path: Path):
        super().__init__(address, ProxyHandler)
        self.upstream = urlsplit(upstream)
        if self.upstream.scheme != "http" or not self.upstream.hostname:
            raise ValueError("The telemetry upstream must be a local HTTP URL")
        self.log_path = log_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", required=True, help="Local model URL ending in /v1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    server = ProxyServer(("127.0.0.1", 0), args.upstream, args.output)
    print(server.server_address[1], flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
