"""Private byte-stream relay: container loopback -> mounted UDS -> exact host telemetry."""

import argparse
import os
import select
import socket
import socketserver
import threading
from pathlib import Path
from urllib.parse import urlsplit


def forward(left: socket.socket, right: socket.socket) -> None:
    sockets = [left, right]
    for item in sockets:
        item.settimeout(30)
    while sockets:
        readable, _, _ = select.select(sockets, [], [], 30)
        if not readable:
            break
        for source in readable:
            data = source.recv(65536)
            target = right if source is left else left
            if not data:
                sockets.remove(source)
                try:
                    target.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
                continue
            target.sendall(data)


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


def handler(connect):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            with connect() as target:
                forward(self.request, target)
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
    server = UnixRelay(str(socket_path), handler(lambda: socket.create_connection(
        ("127.0.0.1", parsed.port), timeout=10)))
    os.chmod(socket_path, 0o600)
    return server


def serve_container(socket_path: Path, port: int = 9000):
    if not socket_path.is_socket() or port != 9000:
        raise ValueError("Expected mounted private socket and fixed loopback port 9000")
    return TcpBridge(("127.0.0.1", port), handler(lambda: connect_unix(socket_path)))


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


def connect_unix(path: Path) -> socket.socket:
    target = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    target.settimeout(10)
    target.connect(str(path))
    return target


if __name__ == "__main__":
    main()
