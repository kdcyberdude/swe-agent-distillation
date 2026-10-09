"""CPU transport checks: engine terminal precedes tool parsing, no density fabrication."""
import asyncio
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import httpx
import e2b_actor_chat_entry_v1 as observer
import e2b_chat_capture_v1 as capture


def fixture():
    rid = 'chatcmpl-e2b-' + 'a'*32
    body = {'model': 'updated', 'request_id': rid.removeprefix('chatcmpl-'), 'max_tokens': 512}
    response = {'model': 'updated', 'id': rid, 'prompt_token_ids': [1, 2],
        'usage': {'prompt_tokens': 2, 'completion_tokens': 2, 'total_tokens': 4},
        'choices': [{'token_ids': [3, 4], 'stop_reason': None, 'finish_reason': 'tool_calls',
            'message': {'tool_calls': [{'type': 'function'}]},
            'logprobs': {'content': [{'token': 'token_id:3', 'logprob': -.1}, {'token': 'token_id:4', 'logprob': -.2}]}}]}
    result = NS(finished=True, request_id=rid, prompt_token_ids=[1, 2], outputs=[
        NS(index=0, token_ids=[3, 4], finish_reason='length', stop_reason=None)])
    return body, response, result


class ChatCaptureTests(unittest.TestCase):
    def test_actual_terminal_keeps_length_when_tool_parser_reports_tools(self):
        body, response, result = fixture()
        row = observer.terminal_row(result, request_id=response['id'], model_name=body['model'])
        self.assertEqual(capture.parse_chat(body, response, row), ([1, 2], [3, 4], [-.1, -.2]))
        self.assertEqual(row['finish_reason'], 'length')
        for change in ({'engine_request_id': response['id']+'-0'}, {'token_ids': [4, 3]}, {'finish_reason': 'error'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                capture.parse_chat(body, response, row | change)
        bad = copy.deepcopy(response)
        bad['choices'][0]['logprobs']['content'][0]['token'] = 'token_id:4'
        with self.assertRaises(ValueError):
            capture.parse_chat(body, bad, row)

    def test_observer_preserves_original_iterator_and_unbound_requests(self):
        body, response, result = fixture()
        partial = copy.deepcopy(result)
        partial.finished = False
        received = []
        class Renderer:
            async def chat_completion_full_generator(self, request, result_generator, request_id, model_name):
                async for item in result_generator:
                    received.append(item)
                return 'original-rendered-response'
        async def results():
            yield partial
            yield result
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)/'terminals'
            original = observer.install(Renderer, output)
            answer = asyncio.run(Renderer().chat_completion_full_generator(body, results(), response['id'], body['model']))
            self.assertEqual(answer, 'original-rendered-response')
            self.assertIs(received[0], partial)
            self.assertIs(received[1], result)
            row = json.loads((output/(response['id']+'.json')).read_text())
            self.assertEqual(row['finish_reason'], 'length')
            self.assertEqual(row['observer_source_sha256'], capture.sha(observer.__file__))
            asyncio.run(Renderer().chat_completion_full_generator(body, results(), 'chatcmpl-frozen', body['model']))
            self.assertEqual(len(list(output.glob('*.json'))), 1)
            Renderer.chat_completion_full_generator = original

    def test_bound_chat_transport_preserves_raw_bytes_and_source_links(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            terminal_dir = directory/'terminals'
            terminal_dir.mkdir()
            identity = {'actor_alias': 'updated', 'actor_worker_pid': 123}
            core = NS(validate_observed_density=lambda **kwargs: kwargs)
            recorder = capture.Capture(run_dir=directory, endpoint='http://127.0.0.1:18080/v1',
                identity=identity, seed=7, adapter_directory=directory/'adapter', terminal_directory=terminal_dir,
                API_server_pid=__import__('os').getpid(), observer_sha256=capture.sha(observer.__file__), core=core)
            arm = []
            def rpc(method, args, path):
                arm.append((method, args))
                value = {'armed': True, 'worker_pid': 123} if method.startswith('e2b_begin') else {
                    'kind': 'stub-only', 'worker_pid': 123, 'engine_request_id': args[0]}
                raw = json.dumps({'results': [value]})
                capture.write(path, {'method': method, 'args': args, 'response_utf8': raw,
                    'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
                return value
            def provider(client, request, *args, **kwargs):
                sent = json.loads(request.read())
                _, response, result = fixture()
                response['id'] = 'chatcmpl-'+sent['request_id']
                result.request_id = response['id']
                row = observer.terminal_row(result, request_id=response['id'], model_name=sent['model'])
                capture.write(terminal_dir/(response['id']+'.json'), row)
                self.assertNotIn('skip_special_tokens', sent)
                return httpx.Response(200, request=request, content=json.dumps(response).encode())
            body = {'model': 'updated', 'messages': [{'role': 'user', 'content': 'issue'}], 'temperature': 1.,
                    'top_p': 1., 'top_k': 0, 'seed': 7, 'max_tokens': 512}
            request = httpx.Request('POST', recorder.endpoint+'/chat/completions', json=body)
            original = request.read().decode()
            with patch.object(httpx.Client, 'send', provider), patch.object(recorder, 'rpc', rpc), \
                 patch.object(recorder, 'post', return_value=({'tokens': [1, 2], 'count': 2}, '{"tokens":[1,2],"count":2}')):
                with recorder, httpx.Client() as client:
                    response = client.send(request)
                self.assertIs(httpx.Client.send, provider)
            self.assertEqual(arm[0][1][0], json.loads(response.read())['id'])
            self.assertEqual(len(recorder.rows), 1)
            row = recorder.rows[0]
            self.assertEqual(row['finish_reason'], 'length')
            self.assertEqual(len(row['direct_source_sha256']), 5)
            for path, digest in row['direct_source_sha256'].items():
                self.assertEqual(capture.sha(path), digest)
            self.assertEqual(json.loads((directory/'chat0.http.json').read_text())['original_request_utf8'], original)

    def test_cleanup_failure_does_not_mask_transport_error(self):
        with tempfile.TemporaryDirectory() as temp:
            recorder = capture.Capture(run_dir=temp, endpoint='http://127.0.0.1:18080/v1',
                identity={'actor_alias': 'updated', 'actor_worker_pid': 1}, seed=7, adapter_directory=temp,
                terminal_directory=temp, API_server_pid=1, observer_sha256='stub', core=NS())
            body = {'model': 'updated', 'temperature': 1, 'top_p': 1, 'top_k': 0, 'seed': 7,
                    'max_tokens': 512, 'messages': [{'role': 'user', 'content': 'issue'}]}
            request = httpx.Request('POST', recorder.endpoint+'/chat/completions', json=body)
            def rpc(method, args, path):
                if method.startswith('e2b_begin'):
                    return {'armed': True, 'worker_pid': 1}
                raise RuntimeError('actor already dead')
            def failed(*args, **kwargs):
                raise RuntimeError('original transport failure')
            with patch.object(httpx.Client, 'send', failed), patch.object(recorder, 'rpc', rpc), \
                 patch.object(recorder, 'post', return_value=({'tokens': [1], 'count': 1}, '{"tokens":[1],"count":1}')):
                with self.assertRaisesRegex(RuntimeError, 'original transport failure'), recorder, httpx.Client() as client:
                    client.send(request)
            self.assertFalse(recorder.active)
            self.assertEqual(json.loads((Path(temp)/'chat0.disarm-error.json').read_text())['error'], 'actor already dead')

    def test_installed_chat_single_prompt_identity_source(self):
        source = Path(capture.__file__).resolve().parents[2]/'.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py'
        self.assertEqual(capture.sha(source), observer.SERVING_SHA)
        self.assertIn('request_id if len(engine_inputs) == 1 else f"{request_id}_{i}"', source.read_text())


if __name__ == '__main__':
    unittest.main()
