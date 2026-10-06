"""One-request, route-restricted private model relay for an isolated container."""

import argparse
import os
import socket
import socketserver
import threading
from pathlib import Path
from urllib.parse import urlsplit


MAX_HEADER = 16 * 1024
MAX_BODY = 32 * 1024 * 1024
ALLOWED = {(b"GET", b"/v1/models"), (b"POST", b"/v1/chat/completions")}


class Rejected(Exception):
    def __init__(self, status: int, reason: str):
        self.status, self.reason = status, reason


def read_request(client: socket.socket) -> bytes:
    """Read exactly one bounded HTTP request before opening the upstream socket."""
    client.settimeout(10)
    data = bytearray()
    while b"\r\n\r\n" not in data:
        chunk = client.recv(min(4096, MAX_HEADER + 1 - len(data)))
        if not chunk:
            raise Rejected(400, "Incomplete headers")
        data.extend(chunk)
        if len(data) > MAX_HEADER:
            raise Rejected(431, "Headers too large")
    header, buffered = bytes(data).split(b"\r\n\r\n", 1)
    lines = header.split(b"\r\n")
    if not lines or any(b"\n" in line or b"\r" in line for line in lines):
        raise Rejected(400, "Malformed headers")
    parts = lines[0].split(b" ")
    if len(parts) != 3 or parts[2] not in (b"HTTP/1.0", b"HTTP/1.1"):
        raise Rejected(400, "Malformed request line")
    method, path, _version = parts
    if (method, path) not in ALLOWED:
        raise Rejected(403, "Route denied")
    fields = {}
    for line in lines[1:]:
        if line.startswith((b" ", b"\t")) or b":" not in line:
            raise Rejected(400, "Malformed header")
        key, value = line.split(b":", 1)
        key = key.strip().lower()
        if not key or any(byte not in b"!#$%&'*+-.^_`|~0123456789abcdefghijklmnopqrstuvwxyz" for byte in key):
            raise Rejected(400, "Malformed header name")
        fields.setdefault(key, []).append(value.strip())
    if len(fields.get(b"host", [])) != 1 or len(fields.get(b"content-length", [])) > 1:
        raise Rejected(400, "Ambiguous Host or length")
    if any(key in fields for key in (b"transfer-encoding", b"expect", b"upgrade",
                                     b"proxy-connection", b"trailer", b"te")):
        raise Rejected(400, "Unsupported framing")
    length_fields = fields.get(b"content-length", [])
    if method == b"POST" and not length_fields:
        raise Rejected(411, "Length required")
    if length_fields and (not length_fields[0].isdigit() or len(length_fields[0]) > 9):
        raise Rejected(400, "Invalid length")
    length = int(length_fields[0]) if length_fields else 0
    if length > MAX_BODY:
        raise Rejected(413, "Body too large")
    if method == b"GET" and length:
        raise Rejected(400, "GET body denied")
    if len(buffered) > length:
        raise Rejected(400, "Pipelining denied")
    body = bytearray(buffered)
    while len(body) < length:
        chunk = client.recv(min(65536, length - len(body)))
        if not chunk:
            raise Rejected(400, "Incomplete body")
        body.extend(chunk)
    # A subsequent request never reaches upstream; reject one already queued.
    client.setblocking(False)
    try:
        if client.recv(1, socket.MSG_PEEK):
            raise Rejected(400, "Pipelining denied")
    except BlockingIOError:
        pass
    finally:
        client.setblocking(True)
    # Remove Connection values from the guest and force upstream to close after this request.
    safe_lines = [line for line in lines[1:] if line.split(b":", 1)[0].strip().lower() != b"connection"]
    return b"\r\n".join([lines[0], *safe_lines, b"Connection: close", b"", b""]) + body


class LimitedThreadServer(socketserver.ThreadingMixIn):
    daemon_threads = True
    request_queue_size = 4
    _limit = threading.BoundedSemaphore(8)

    def process_request(self, request, client_address):
        if not self._limit.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._limit.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._limit.release()


def host_handler(port: int):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                request = read_request(self.request)
            except Rejected as exc:
                payload = f"{exc.status} {exc.reason}\n".encode()
                self.request.sendall(b"HTTP/1.1 " + str(exc.status).encode() + b" Rejected\r\n"
                    + b"Connection: close\r\nContent-Length: " + str(len(payload)).encode()
                    + b"\r\n\r\n" + payload)
                return
            with socket.create_connection(("127.0.0.1", port), timeout=10) as upstream:
                upstream.settimeout(120)
                upstream.sendall(request)
                while True:
                    chunk = upstream.recv(65536)
                    if not chunk:
                        break
                    self.request.sendall(chunk)
    return Handler


def bridge_handler(socket_path: Path):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                upstream.settimeout(10)
                upstream.connect(str(socket_path))
                self.request.settimeout(120)
                upstream.settimeout(120)
                sockets = (self.request, upstream)
                import select
                while True:
                    ready, _, _ = select.select(sockets, [], [], 120)
                    if not ready:
                        return
                    for source in ready:
                        chunk = source.recv(65536)
                        if not chunk:
                            return
                        (upstream if source is self.request else self.request).sendall(chunk)
    return Handler


class UnixRelay(LimitedThreadServer, socketserver.UnixStreamServer):
    pass


class TcpBridge(LimitedThreadServer, socketserver.TCPServer):
    allow_reuse_address = False


def serve_host(socket_path: Path, telemetry_url: str):
    parsed = urlsplit(telemetry_url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or not parsed.port or
            parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        raise ValueError("Telemetry target must be exact host loopback HTTP origin")
    if socket_path.exists():
        raise FileExistsError(socket_path)
    server = UnixRelay(str(socket_path), host_handler(parsed.port))
    os.chmod(socket_path, 0o600)
    return server


def serve_container(socket_path: Path, port: int = 9000):
    if not socket_path.is_socket() or port != 9000:
        raise ValueError("Expected mounted private socket and fixed loopback port 9000")
    return TcpBridge(("127.0.0.1", port), bridge_handler(socket_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("host", "container"))
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--telemetry-url")
    args = parser.parse_args()
    if args.mode == "host":
        if not args.telemetry_url:
            parser.error("host mode requires telemetry URL")
        server = serve_host(args.socket, args.telemetry_url)
    else:
        if args.telemetry_url:
            parser.error("container mode forbids telemetry URL")
        server = serve_container(args.socket)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        if args.mode == "host":
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
