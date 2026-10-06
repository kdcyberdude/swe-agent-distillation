"""CPU-only transport check for the unapplied BF16 top-k candidate."""

import ast
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import litellm


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_top_k_unfiltered_candidate.patch")
SOURCE = ROOT / "benchmarks/run_one.py"
SOURCE_SHA256 = "976d5a19d07ceb02d8de975b5a0d5dd216f9ac42d414d2318f5a65c3ce46c484"


def patched_source(directory: Path) -> str:
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA256
    target = directory / "benchmarks/run_one.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(SOURCE.read_bytes())
    subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(directory),
                    "-i", str(PATCH)], check=True)
    return target.read_text()


def extra_bodies(source: str, *, model: str, capture_training_data: bool) -> tuple[dict, dict]:
    """Evaluate the candidate's two extra_body expressions, not test copies."""
    function = next(node for node in ast.parse(source).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_mini")
    assignments = [node for node in ast.walk(function) if isinstance(node, ast.Assign)]
    agent_update = next(node for node in ast.walk(function)
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "update" and isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "model_kwargs" and any(
                            key.arg == "extra_body" for key in node.keywords))
    agent = next(key.value for key in agent_update.keywords if key.arg == "extra_body")
    summary = next(node.value for node in assignments if any(
        isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
        and target.value.id == "summary_kwargs" and isinstance(target.slice, ast.Constant)
        and target.slice.value == "extra_body" for target in node.targets))
    scope = {"model": model, "capture_training_data": capture_training_data}
    return (eval(compile(ast.Expression(agent), str(PATCH), "eval"), {}, scope),
            eval(compile(ast.Expression(summary), str(PATCH), "eval"), {}, scope))


class Upstream(BaseHTTPRequestHandler):
    bodies = []

    def do_POST(self):
        self.__class__.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        body = json.dumps({"id": "test", "object": "chat.completion", "created": 0,
                           "model": "gemma-4-31b-it", "choices": [{"index": 0,
                           "message": {"role": "assistant", "content": "ok"},
                           "finish_reason": "stop"}], "usage": {"prompt_tokens": 1,
                           "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class CandidateTest(unittest.TestCase):
    def test_bf16_agent_and_summary_reach_upstream_and_telemetry(self):
        spec = importlib.util.spec_from_file_location(
            "telemetry_proxy", ROOT / "benchmarks/telemetry_proxy.py")
        telemetry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(telemetry)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = patched_source(directory)
            compile(source, "candidate/run_one.py", "exec")
            agent, summary = extra_bodies(source, model="gemma-4-31b-it",
                                          capture_training_data=True)
            self.assertEqual(agent["top_k"], summary["top_k"])
            self.assertEqual(agent["top_k"], 0)
            self.assertEqual(summary["chat_template_kwargs"], {"enable_thinking": False})
            self.assertNotIn("top_k", extra_bodies(source, model="gemma-4-31b-it-qat-w4a16-ct",
                                                   capture_training_data=True)[0])
            self.assertNotIn("top_k", extra_bodies(source, model="gemma-4-31b-it",
                                                   capture_training_data=False)[1])

            Upstream.bodies = []
            upstream = HTTPServer(("127.0.0.1", 0), Upstream)
            upstream_thread = Thread(target=upstream.serve_forever, daemon=True)
            upstream_thread.start()
            log_path = directory / "llm_requests.jsonl"
            proxy = telemetry.ProxyServer(("127.0.0.1", 0),
                f"http://127.0.0.1:{upstream.server_port}/v1", log_path)
            proxy_thread = Thread(target=proxy.serve_forever, daemon=True)
            proxy_thread.start()
            try:
                for extra in (agent, summary):
                    litellm.completion(model="hosted_vllm/gemma-4-31b-it",
                        api_base=f"http://127.0.0.1:{proxy.server_port}/v1",
                        messages=[{"role": "user", "content": "test"}],
                        temperature=1, top_p=1, extra_body=extra)
            finally:
                proxy.shutdown()
                proxy.server_close()
                upstream.shutdown()
                upstream.server_close()
            self.assertEqual([body["top_k"] for body in Upstream.bodies], [0, 0])
            starts = [json.loads(line) for line in log_path.read_text().splitlines()
                      if json.loads(line)["event"] == "model_call_started"]
            self.assertEqual(len(starts), 2)
            self.assertEqual([event["forwarded_parameters"]["top_k"] for event in starts],
                             [0, 0])


if __name__ == "__main__":
    unittest.main()
