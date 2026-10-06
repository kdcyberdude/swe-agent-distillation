import http.server
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.request

from openscience_workstation_lab.adapters import openscience_socket_relay_v2 as relay


class FakeModel(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.seen.append((self.path, json.loads(body)))
        payload = {"choices": [{"message": {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash",
                                                       "arguments": "{\"command\":\"pwd\"}"}}]}}]}
        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, *_args):
        pass


class RelayTests(unittest.TestCase):
    def test_local_chat_tool_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeModel)
            socket_path = Path(directory) / "model.sock"
            host = relay.serve_host(socket_path, f"http://127.0.0.1:{model.server_port}")
            bridge = relay.TcpBridge(("127.0.0.1", 0), relay.handler(
                lambda: relay.connect_unix(socket_path)))
            servers = (model, host, bridge)
            threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in servers]
            for thread in threads:
                thread.start()
            try:
                request = {"model": "fake", "messages": [{"role": "user", "content": "pwd"}],
                           "tools": [{"type": "function", "function": {"name": "bash"}}]}
                url = f"http://127.0.0.1:{bridge.server_address[1]}/v1/chat/completions"
                with urllib.request.urlopen(urllib.request.Request(
                        url, data=json.dumps(request).encode(),
                        headers={"Content-Type": "application/json"}), timeout=5) as response:
                    result = json.load(response)
                self.assertEqual(FakeModel.seen[-1], ("/v1/chat/completions", request))
                self.assertEqual(result["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "bash")
            finally:
                for server in servers:
                    server.shutdown()
                    server.server_close()
                for thread in threads:
                    thread.join(timeout=2)

    def test_target_must_be_exact_loopback(self):
        with tempfile.TemporaryDirectory() as directory:
            for url in ("http://localhost:8000", "http://127.0.0.1:8000/v1",
                        "https://127.0.0.1:8000", "http://127.0.0.1:8000?x=1"):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    relay.serve_host(Path(directory) / "model.sock", url)


if __name__ == "__main__":
    unittest.main()
