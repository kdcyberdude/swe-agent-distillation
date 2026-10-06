"""Historical 183-token CPU join and focused faults; no GPU or fresh episode."""
import copy
import json
from pathlib import Path
import sys
import unittest
import tempfile
import shutil
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_complete_capture_v1 as capture

ARCHIVE = capture.original.LAB / 'experiments/VLLM30V2NATURAL17'


def historical():
    request_raw = (ARCHIVE / 'action.request.body').read_bytes()
    response_raw = (ARCHIVE / 'action.response.body').read_bytes()
    request, response = json.loads(request_raw), json.loads(response_raw)
    selected = json.loads((ARCHIVE / 'pre_request_attestation.json').read_text())
    terminal_path, = (ARCHIVE / 'capture').glob('terminal-*.json')
    terminal, link = capture.private_json(terminal_path)
    proxy = {'pid': 12345, 'start_ticks': 123456, 'upstream_endpoint': 'http://127.0.0.1:8023/v1',
             'listen_host': '127.0.0.1', 'listen_port': 38881, 'listener_sha256': 'a' * 64}
    http = {'origin': 'actual_loopback_HTTP', 'http_status': 200, 'request_kind': 'agent',
            'method': 'POST', 'url': 'http://127.0.0.1:38881/v1/chat/completions',
            'request_body_utf8': request_raw.decode(), 'request_body_sha256': capture.sha(request_raw),
            'response_body_utf8': response_raw.decode(), 'response_body_sha256': capture.sha(response_raw),
            'proxy_pid': proxy['pid'], 'proxy_start_ticks': proxy['start_ticks'],
            'proxy_upstream_endpoint': proxy['upstream_endpoint'], 'proxy_listen_port': proxy['listen_port'],
            'proxy_listener_binding_sha256': proxy['listener_sha256']}
    kwargs = {'capture': ARCHIVE / 'capture', 'resident_dir': ARCHIVE / 'resident', 'selected': selected,
              'terminal': terminal, 'terminal_link': link, 'expected_seed': request['seed'], 'expected_proxy': proxy}
    return http, kwargs, request, response


def alter_body(http, key, transform):
    row = copy.deepcopy(http)
    body = json.loads(row[key + '_body_utf8'])
    transform(body)
    raw = json.dumps(body).encode()
    row[key + '_body_utf8'] = raw.decode()
    row[key + '_body_sha256'] = capture.sha(raw)
    return row


class CompleteCaptureTests(unittest.TestCase):
    def test_complete_attempt_associations_and_missing_tokenizer_or_unjoined_receipts(self):
        http, kwargs, request, response = historical()
        for arm in ('valid', 'tokenizer_ids', 'extra_worker', 'missing_PP_finish'):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                artifact, run_dir = root / 'service', root / 'attempt'
                artifact.mkdir(); run_dir.mkdir()
                for name in ('capture', 'resident', 'imports'):
                    (artifact / name).mkdir(mode=0o700)
                service = SimpleNamespace(selected=kwargs['selected'])
                validator = capture.AttemptValidator(artifact=artifact, service=service)
                for path in (ARCHIVE / 'capture').glob('*.json'):
                    shutil.copy2(path, artifact / 'capture' / path.name)
                for path in (ARCHIVE / 'resident').glob('*request-*.json'):
                    shutil.copy2(path, artifact / 'resident' / path.name)
                terminal_pid = kwargs['terminal']['pid']
                for path in (ARCHIVE / 'imports').glob(f'*{terminal_pid}-*.json'):
                    shutil.copy2(path, artifact / 'imports' / path.name)
                def save(name, row):
                    path = run_dir / name
                    path.write_text(json.dumps(row) + '\n'); path.chmod(0o600)
                proxy = {key: value for key, value in kwargs['expected_proxy'].items()
                         if key not in ('listen_host', 'listen_port', 'listener_sha256')}
                proxy['command'] = [str(capture.original.AGENT_PYTHON), str(capture.original.ROOT / 'benchmarks/telemetry_proxy.py'),
                    '--upstream', 'http://127.0.0.1:8023/v1', '--output', str(run_dir / 'llm_requests.jsonl'), '--metadata-json', '{}']
                save('actual_telemetry_proxy_binding_v2.json', proxy)
                listener = {'pid': proxy['pid'], 'socket_owner_pid': proxy['pid'], 'start_ticks': proxy['start_ticks'],
                    'upstream_endpoint': proxy['upstream_endpoint'], 'listen_host': '127.0.0.1', 'listen_port': 38881}
                save('actual_telemetry_proxy_listener_v2.json', listener)
                actual = {**http, 'ordinal': 0, 'pid': 7001, 'time_ns': 20,
                    'proxy_listener_binding_sha256': capture.original.sha256(run_dir / 'actual_telemetry_proxy_listener_v2.json')}
                save('actual_http_calls.jsonl', actual)
                save('training_calls.jsonl', {'segment_index': 0, 'response': response,
                    'prompt_token_ids': response['prompt_token_ids'], 'completion_token_ids': response['choices'][0]['token_ids'],
                    'selected_logprobs': [row['logprob'] for row in response['choices'][0]['logprobs']['content']]})
                save('context_requests.jsonl', {'request_kind': 'agent', 'segment_index': 0,
                    'messages': request['messages'], 'seed': request['seed'], 'max_tokens': request['max_tokens'],
                    'input_token_ids': response['prompt_token_ids']})
                save('actual_tokenizer_calls_v2.jsonl', {'origin': 'actual_ContextManager_tokenize_return', 'ordinal': 0,
                    'pid': 7001, 'time_ns': 10, 'messages': request['messages'], 'tools': True, 'model': request['model'],
                    'input_tokens': len(response['prompt_token_ids']), 'input_token_ids': response['prompt_token_ids']
                        if arm != 'tokenizer_ids' else [999]})
                if arm == 'extra_worker':
                    path = artifact / 'capture/worker-unjoined-fixture.json'; path.write_text('{}'); path.chmod(0o600)
                if arm == 'missing_PP_finish':
                    path = next((artifact / 'resident').glob('post-request-pp2-*.json')); path.unlink()
                receipt = {'status': 'complete', 'rollout_id': 'synthetic_CPU_fixture', 'calls': 1}
                with patch.object(capture.original, 'validate_episode', return_value=receipt):
                    if arm == 'valid':
                        result = validator(run_dir, seed=request['seed'])
                        self.assertTrue(result['complete_worker_native_HTTP_segment_join_verified'])
                        self.assertFalse(result['optimizer_admission'])
                        proof = json.loads((run_dir / 'complete_capture_join_v1.json').read_text())
                        self.assertEqual(len(proof['joins'][0]['worker']), 183)
                        self.assertFalse(proof['full_resident_weight_equivalence_verified'])
                    else:
                        with self.assertRaises((ValueError, FileNotFoundError)):
                            validator(run_dir, seed=request['seed'])
                        self.assertFalse((run_dir / 'complete_capture_join_v1.json').exists())

    def test_all_historical_tokens_reasoning_tools_terminal_and_PP3_join(self):
        http, kwargs, request, response = historical()
        result = capture.join_call(http, **kwargs)
        self.assertEqual(len(result['result']['generated_token_ids']), 183)
        self.assertEqual(result['result']['generated_token_ids'][-1], 50)
        self.assertEqual(len(result['worker']), 183)
        self.assertEqual(len(result['all_pp']), 3)
        self.assertTrue(result['learning_actions'])
        call = {'response': copy.deepcopy(response)}
        context = {'max_tokens': request['max_tokens'], 'messages': request['messages'], 'seed': request['seed']}
        capture.bind_runner_context(request, response, call, context, learning_actions=True)
        import torch
        self.assertFalse(torch.cuda.is_initialized())

    def test_wrong_missing_seed_reasoning_flag_budget_status_proxy_or_tokens_fail(self):
        http, kwargs, _, _ = historical()
        bad = [alter_body(http, 'request', lambda body: body.pop('seed')),
               alter_body(http, 'request', lambda body: body.update(seed=kwargs['expected_seed'] + 1)),
               alter_body(http, 'request', lambda body: body.update(include_reasoning=False)),
               alter_body(http, 'request', lambda body: body.update(max_tokens=2049)),
               {**http, 'http_status': 500}, {**http, 'method': 'GET'},
               {**http, 'proxy_pid': 9999}, {**http, 'proxy_start_ticks': 1},
               {**http, 'url': 'http://127.0.0.1:38882/v1/chat/completions'},
               {**http, 'proxy_upstream_endpoint': 'http://127.0.0.1:8037/v1'},
               alter_body(http, 'response', lambda body: body['choices'][0]['token_ids'].pop())]
        for index, row in enumerate(bad):
            with self.subTest(index=index), self.assertRaises(ValueError):
                capture.join_call(row, **kwargs)

    def test_worker_and_PP_finish_faults_fail(self):
        http, kwargs, _, _ = historical()
        original = capture.private_json
        for arm in ('worker_gap', 'post_changed', 'pre_adapter', 'terminal_import'):
            def fault(path):
                row, link = original(path)
                row = copy.deepcopy(row)
                if arm == 'worker_gap' and path.name.startswith('worker-') and row.get('position') == 0:
                    row['position'] = 1
                if arm == 'post_changed' and path.name.startswith('post-request-pp0-'):
                    row['selected_base_identity_unchanged'] = False
                if arm == 'pre_adapter' and path.name.startswith('request-pp1-'):
                    row['lora_request'] = 'unexpected-adapter'
                return row, link
            with self.subTest(arm=arm):
                if arm == 'terminal_import':
                    original_json = capture.resident._json
                    def wrong_import(path):
                        row, digest = original_json(path)
                        if 'engine_output_processor' in path.name:
                            row = {**row, 'staged_sha256': '0' * 64}
                        return row, digest
                    with patch.object(capture.resident, '_json', side_effect=wrong_import), self.assertRaises(ValueError):
                        capture.join_call(http, **kwargs)
                else:
                    with patch.object(capture, 'private_json', side_effect=fault), self.assertRaises(ValueError):
                        capture.join_call(http, **kwargs)

    def test_serialized_cap_messages_actions_and_compactor_learning_faults_fail(self):
        _, _, request, response = historical()
        call = {'response': copy.deepcopy(response)}
        context = {'max_tokens': request['max_tokens'], 'messages': request['messages'], 'seed': request['seed']}
        for delta in ({'max_tokens': 2048}, {'messages': [{'role': 'user', 'content': 'changed'}]}, {'tools': []}):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                capture.bind_runner_context({**request, **delta}, response, call, context, learning_actions=True)
        changed = copy.deepcopy(call)
        changed['response']['choices'][0]['message']['tool_calls'][0]['function']['arguments'] = '{"command":"changed"}'
        with self.assertRaises(ValueError):
            capture.bind_runner_context(request, response, changed, context, learning_actions=True)
        changed = copy.deepcopy(call)
        changed['response']['choices'][0]['message']['reasoning'] = 'changed'
        with self.assertRaises(ValueError):
            capture.bind_runner_context(request, response, changed, context, learning_actions=True)
        summary = {**request, 'tools': [], 'chat_template_kwargs': {'enable_thinking': False}}
        summary_call = {**call, 'learning_actions': False, 'request': {'messages': summary['messages']}}
        capture.bind_runner_context(summary, response, summary_call, context, learning_actions=False)
        with self.assertRaises(ValueError):
            capture.bind_runner_context(summary, response, {**summary_call, 'learning_actions': True},
                                        context, learning_actions=False)


if __name__ == '__main__':
    unittest.main()
