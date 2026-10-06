import http.server
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

from openscience_workstation_lab.adapters import openscience_socket_relay_v3 as relay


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
        self.seen.append(("POST", self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(b'data: {"choices":[{"delta":{"tool_calls":[')
        self.wfile.flush()
        time.sleep(0.12)
        self.wfile.write(b'{"function":{"name":"bash"}}]}}]}\n\ndata: [DONE]\n\n')
        self.wfile.flush()

    def log_message(self, *_args):
        pass


class RelayTests(unittest.TestCase):
    def setUp(self):
        FakeModel.seen = []
        self.tmp = tempfile.TemporaryDirectory()
        self.socket_path = Path(self.tmp.name) / "model.sock"
        self.model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
        self.host = relay.serve_host(self.socket_path, f"http://127.0.0.1:{self.model.server_port}")
        self.bridge = relay.TcpBridge(("127.0.0.1", 0), relay.bridge_handler(self.socket_path))
        self.servers = (self.model, self.host, self.bridge)
        self.threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in self.servers]
        for thread in self.threads:
            thread.start()

    def tearDown(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=2)
        self.tmp.cleanup()

    def raw(self, request):
        with socket.create_connection(self.bridge.server_address, timeout=3) as stream:
            stream.settimeout(3)
            stream.sendall(request)
            response = bytearray()
            while True:
                chunk = stream.recv(65536)
                if not chunk:
                    break
                response.extend(chunk)
            return bytes(response)

    def test_models_and_streamed_tool_call(self):
        response = self.raw(b"GET /v1/models HTTP/1.1\r\nHost: fake\r\n\r\n")
        self.assertIn(b"200 OK", response)
        self.assertIn(b'"id":"fake"', response)
        body = b'{"model":"fake","stream":true}'
        request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\n"
                   + b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        response = self.raw(request)
        self.assertIn(b'"name":"bash"', response)
        self.assertIn(b"data: [DONE]", response)
        self.assertEqual(FakeModel.seen, [("GET", "/v1/models"),
                                          ("POST", "/v1/chat/completions", body)])

    def test_denied_routes_and_ambiguous_framing_never_reach_model(self):
        cases = (
            b"GET /v1/admin HTTP/1.1\r\nHost: fake\r\n\r\n",
            b"CONNECT example.com:80 HTTP/1.1\r\nHost: fake\r\n\r\n",
            b"GET http://127.0.0.1/v1/models HTTP/1.1\r\nHost: fake\r\n\r\n",
            b"GET /v1/models?x=1 HTTP/1.1\r\nHost: fake\r\n\r\n",
            b"GET /v1/models HTTP/1.1\r\nHost: fake\r\nTransfer-Encoding: chunked\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n",
            b"GET /v1/models HTTP/1.1\r\nHost: fake\r\n\r\n"
            b"GET /v1/admin HTTP/1.1\r\nHost: fake\r\n\r\n",
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: fake\r\nContent-Length: 33554433\r\n\r\n",
        )
        for request in cases:
            with self.subTest(request=request[:60]):
                response = self.raw(request)
                self.assertIn(b"Rejected", response)
        self.assertEqual(FakeModel.seen, [])

    def test_later_pipelined_request_is_never_forwarded(self):
        with socket.create_connection(self.bridge.server_address, timeout=3) as stream:
            stream.settimeout(3)
            stream.sendall(b"GET /v1/models HTTP/1.1\r\nHost: fake\r\n\r\n")
            self.assertIn(b"200 OK", stream.recv(65536))
            try:
                stream.sendall(b"GET /v1/admin HTTP/1.1\r\nHost: fake\r\n\r\n")
            except OSError:
                pass
        time.sleep(0.05)
        self.assertEqual(FakeModel.seen, [("GET", "/v1/models")])


if __name__ == "__main__":
    unittest.main()
