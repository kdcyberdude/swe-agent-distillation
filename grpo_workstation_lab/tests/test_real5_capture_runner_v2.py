"""Bounded CPU HTTP fixture; never loads a model or executes actor tools."""
import json
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import threading
import unittest
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_capture_runner_v2 as capture


class CaptureRunnerTests(unittest.TestCase):
    def test_tokenizer_wrapper_preserves_return_and_records_exact_actual_ids(self):
        sys.path.insert(0, str(capture.prior.ROOT / 'benchmarks'))
        import resum_context
        original_tokenize = resum_context.ContextManager.tokenize
        try:
            resum_context.ContextManager.tokenize = lambda self, messages, tools: (3, [101, 102, 103])
            with tempfile.TemporaryDirectory() as directory:
                capture.install_context_tokenizer_capture(Path(directory))
                owner = SimpleNamespace(model='base-fixture', summary_model='base-fixture')
                messages = [{'role': 'user', 'content': 'CPU tokenizer fixture'}]
                self.assertEqual(resum_context.ContextManager.tokenize(owner, messages, tools=False), (3, [101, 102, 103]))
                row = json.loads((Path(directory) / 'actual_tokenizer_calls_v2.jsonl').read_text())
                self.assertEqual(row['input_token_ids'], [101, 102, 103])
                self.assertEqual(row['input_tokens'], 3)
                self.assertEqual(row['messages'], messages)
                self.assertFalse(row['tools'])
                self.assertEqual(row['chat_template_kwargs'], {'enable_thinking': False})
        finally:
            resum_context.ContextManager.tokenize = original_tokenize

    def test_reasoning_history_is_prepared_before_both_template_and_inference(self):
        from litellm.llms.hosted_vllm.chat.transformation import HostedVLLMChatConfig
        from minisweagent.models.litellm_model import LitellmModel
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        messages = [{'role': 'user', 'content': 'CPU fixture'},
            {'role': 'assistant', 'content': None, 'reasoning_content': 'CPU reasoning retained in durable history',
             'thinking_blocks': [{'type': 'thinking', 'thinking': 'CPU fixture'}],
             'tool_calls': [{'id': 'fixture-tool', 'type': 'function',
                            'function': {'name': 'bash', 'arguments': '{"command":"echo CPU fixture"}'}}]},
            {'role': 'tool', 'tool_call_id': 'fixture-tool', 'content': 'CPU tool result'}]
        original_messages = copy.deepcopy(messages)
        transformed = HostedVLLMChatConfig()._transform_messages(copy.deepcopy(messages),
            model=capture.prior.MODEL.split('/', 1)[1], is_async=False)
        from litellm.litellm_core_utils.prompt_templates.common_utils import strip_none_values_from_message
        transformed = [strip_none_values_from_message(message) for message in transformed]
        self.assertEqual(capture.normalize_hosted_messages(messages), transformed)
        template = ImmutableSandboxedEnvironment().from_string(
            (capture.prior.ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/chat_template.jinja').read_text())
        def render(value):
            return template.render(messages=value, tools=[], bos_token='<bos>', add_generation_prompt=True,
                                   enable_thinking=True, raise_exception=lambda reason: (_ for _ in ()).throw(ValueError(reason)))
        self.assertNotEqual(render(messages), render(transformed))
        original_prepare = LitellmModel._prepare_messages_for_api
        try:
            capture.install_message_preparation()
            model = LitellmModel(model_name=capture.prior.MODEL, cost_tracking='ignore_errors')
            context_prepared = model._prepare_messages_for_api(messages)
            self.assertEqual(render(context_prepared), render(transformed))
            self.assertEqual(model._prepare_messages_for_api(context_prepared), transformed)
            self.assertEqual(messages, original_messages)
        finally:
            LitellmModel._prepare_messages_for_api = original_prepare

    def test_explicit_neutral_controls_preserve_seed_budget_and_messages(self):
        request = {'model': capture.prior.MODEL, 'messages': [{'role': 'user', 'content': 'CPU fixture'}],
                   'max_tokens': 2048, 'seed': 2026092900, 'temperature': 1, 'top_p': 1,
                   'logprobs': True, 'top_logprobs': 0,
                   'extra_body': {'top_k': 0, 'return_token_ids': True, 'return_tokens_as_token_ids': True}}
        result, kind = capture.explicit_neutral_request(request)
        self.assertEqual(kind, 'agent')
        for key in ('model', 'messages', 'max_tokens', 'seed', 'temperature', 'top_p'):
            self.assertEqual(result[key], request[key])
        self.assertNotIn('n', request)
        for value in ({'temperature': .9}, {'n': 2}, {'stream': True},
                      {'extra_body': {**request['extra_body'], 'include_reasoning': False}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                capture.explicit_neutral_request({**request, **value})
        summary = {key: value for key, value in request.items() if key not in ('logprobs', 'top_logprobs', 'extra_body')}
        summary['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
        transformed, role = capture.explicit_neutral_request(summary)
        self.assertEqual(role, 'frozen_compactor')
        self.assertTrue(transformed['logprobs'])
        self.assertEqual(transformed['extra_body']['chat_template_kwargs'], summary['extra_body']['chat_template_kwargs'])

    def test_actual_litellm_HTTP_through_owned_proxy_preserves_raw_body_and_response(self):
        import httpx
        import litellm
        received = []
        response_body = {'id': 'chatcmpl-k6-cpu-fixture', 'object': 'chat.completion', 'created': 1,
            'model': capture.prior.MODEL.split('/', 1)[1], 'prompt_token_ids': [101, 102],
            'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'stop_reason': None,
                'token_ids': [11, 50], 'message': {'role': 'assistant', 'content': None,
                    'reasoning': 'CPU fixture reasoning', 'tool_calls': [{'id': 'cpu-tool-1', 'type': 'function',
                        'function': {'name': 'bash', 'arguments': '{"command":"echo CPU fixture"}'}}]},
                'logprobs': {'content': [{'token': 'token_id:11', 'logprob': -1., 'bytes': None, 'top_logprobs': []},
                                         {'token': 'token_id:50', 'logprob': -.5, 'bytes': None, 'top_logprobs': []}]}}],
            'usage': {'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4}}

        class Fixture(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                received.append(body)
                raw = json.dumps(response_body).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def log_message(self, *args):
                pass

        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Fixture)
        thread = threading.Thread(target=upstream.serve_forever, daemon=True)
        thread.start()
        process = None
        original_popen, original_send = subprocess.Popen, httpx.Client.send
        try:
            with tempfile.TemporaryDirectory() as directory:
                run_dir = Path(directory)
                endpoint = f'http://127.0.0.1:{upstream.server_port}/v1'
                with patch.object(capture, 'EXPECTED_SERVICE_URL', endpoint), patch.dict(os.environ,
                    {'GRPO_LAB_K6_EXPECTED_BASE_URL': endpoint}):
                    capture.install_proxy_binding(run_dir)
                    process = subprocess.Popen([sys.executable, str(capture.prior.ROOT / 'benchmarks/telemetry_proxy.py'),
                        '--upstream', endpoint, '--output', str(run_dir / 'llm_requests.jsonl'),
                        '--metadata-json', '{"synthetic_CPU_protocol_fixture":true}'],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    with selectors.DefaultSelector() as selector:
                        selector.register(process.stdout, selectors.EVENT_READ)
                        self.assertTrue(selector.select(timeout=5), 'CPU proxy did not become ready')
                    port = int(process.stdout.readline())
                    capture.install_http_capture(httpx, run_dir)
                    request, _ = capture.explicit_neutral_request({'model': capture.prior.MODEL,
                        'messages': [{'role': 'user', 'content': 'CPU protocol fixture'}],
                        'api_base': f'http://127.0.0.1:{port}/v1', 'api_key': 'local-fixture', 'timeout': 5,
                        'seed': 2026092900, 'max_tokens': 2048, 'temperature': 1, 'top_p': 1,
                        'logprobs': True, 'top_logprobs': 0, 'extra_body': {'top_k': 0}})
                    token = capture.REQUEST_KIND.set('agent')
                    try:
                        result = litellm.completion(**request)
                    finally:
                        capture.REQUEST_KIND.reset(token)
                    followup = copy.deepcopy(request)
                    followup['messages'] += [{'role': 'assistant', 'content': None,
                        'reasoning_content': 'CPU fixture reasoning', 'tool_calls': response_body['choices'][0]['message']['tool_calls']},
                        {'role': 'tool', 'tool_call_id': 'cpu-tool-1', 'content': 'CPU fixture result'}]
                    followup['messages'] = capture.normalize_hosted_messages(followup['messages'])
                    token = capture.REQUEST_KIND.set('agent')
                    try:
                        litellm.completion(**followup)
                    finally:
                        capture.REQUEST_KIND.reset(token)
                    rows = [json.loads(line) for line in (run_dir / 'actual_http_calls.jsonl').read_text().splitlines()]
                    self.assertEqual(len(rows), 2)
                    self.assertEqual(rows[0]['request_body_utf8'].encode(), received[0])
                    self.assertEqual(rows[1]['request_body_utf8'].encode(), received[1])
                    self.assertEqual(json.loads(received[1])['messages'], followup['messages'])
                    self.assertEqual(json.loads(rows[0]['response_body_utf8']), response_body)
                    body = json.loads(received[0])
                    self.assertEqual(body['seed'], 2026092900)
                    self.assertTrue(body['include_reasoning'])
                    self.assertEqual(body['top_k'], 0)
                    self.assertEqual(body['max_tokens'], 2048)
                    self.assertEqual(rows[0]['proxy_pid'], process.pid)
                    self.assertEqual(rows[0]['proxy_listen_port'], port)
                    sdk = result.model_dump(mode='json')
                    self.assertEqual(sdk['id'], response_body['id'])
                    self.assertEqual(sdk['choices'][0]['message']['tool_calls'][0]['function'],
                                     response_body['choices'][0]['message']['tool_calls'][0]['function'])
                    self.assertEqual(rows[0]['http_status'], 200)
        finally:
            subprocess.Popen, httpx.Client.send = original_popen, original_send
            if process is not None:
                process.terminate()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate(timeout=5)
            upstream.shutdown()
            upstream.server_close()
            thread.join(timeout=2)


if __name__ == '__main__':
    unittest.main()
