"""Tiny private chat-capacity/routing proof; no HTTP, model, Docker or GPU.

Actual original send/parse/cleanup bodies run against explicit CPU transport
fakes. Sampler/learner/real-grader arithmetic remains the frozen source.
"""
import ast
import copy
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import e2b_chat_capture_eight_request_resume_20261008 as capture
import e2b_eight_step_collector_v2_resume_20261008 as collector
import e2b_eight_step_collector_resume_20261008 as old_collector
import e2b_grpo_eight_request_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent


class URL:
    def __init__(self, value): self.value, self.path = str(value), urlsplit(str(value)).path
    def __str__(self): return self.value


class Request:
    def __init__(self, method, url, *, headers=None, content=b'', extensions=None):
        self.method, self.url = method, URL(url)
        self.headers, self.extensions, self.content = headers or {}, extensions or {}, content
    def read(self): return self.content


def main():
    began = time.monotonic()
    assert sorted(os.sched_getaffinity(0)) == [36, 37]
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    def rejected(name, call):
        try: call()
        except (ValueError, KeyError, AssertionError, FileNotFoundError):
            checks.append(name); return
        raise AssertionError('Invalid fake accepted: ' + name)
    original = capture.SOURCE.read_text()
    check('sole_capacity_literal_inverse_entire_bytes',
        capture.module_source().replace('len(self.rows) < 8', 'len(self.rows) < 2') == original)
    source = collector.collector_source().replace(
        'STEP_BUDGET_SOURCE, CHAT_CAPTURE_SOURCE, CHAT_CAPTURE_ROUTE,', 'STEP_BUDGET_SOURCE,').replace(
        "'CHAT_CAPTURE_SOURCE': CHAT_CAPTURE_SOURCE, 'CHAT_CAPTURE_ROUTE': CHAT_CAPTURE_ROUTE, ", '').replace(
        '    install_capture(original, packet, output)\n', '')
    check('private_collector_inverse_entire_bytes', source == old_collector.collector_source())
    check('original_eight_step_body_unchanged', collector.episode_source(
        collector.basis.load(collector.basis.EPISODE, '_eight_request_episode_toy').module_source())
        == old_collector.episode_source(old_collector.basis.load(old_collector.basis.EPISODE, '_eight_request_episode_old').module_source()))
    old_tree = ast.parse((HERE / 'e2b_grpo_eight_step_readout_resume_20261008.py').read_text())
    new_tree = ast.parse(Path(reader.__file__).read_text())
    old_functions = {node.name: node for node in old_tree.body if isinstance(node, ast.FunctionDef)}
    new_functions = {node.name: node for node in new_tree.body if isinstance(node, ast.FunctionDef)}
    for name in ('committed', 'committed_packet', 'roles', 'read', 'pin', 'main'):
        check('unchanged_reader_' + name, ast.dump(old_functions[name], include_attributes=False)
            == ast.dump(new_functions[name], include_attributes=False))
    endpoint = 'http://127.0.0.1:18080/v1'
    old_httpx = sys.modules.get('httpx')
    sys.modules['httpx'] = SimpleNamespace(Request=Request)
    try:
        with tempfile.TemporaryDirectory(prefix='e2b-eight-request-proof-') as temporary:
            root = Path(temporary)
            body = {'model': 'frozen-nonzero-actor', 'temperature': 1, 'top_p': 1, 'top_k': 0,
                'seed': 731731, 'max_tokens': 512, 'messages': [{'role': 'user', 'content': 'CPU fake'}]}
            def request(value=None, path='/v1/chat/completions'):
                return Request('POST', endpoint.removesuffix('/v1') + path,
                    content=json.dumps(body if value is None else value).encode())
            def make(cls, label):
                run = root / label; run.mkdir(); terminal = run / 'terminal'; terminal.mkdir()
                observations, transport = [], []
                identity = {'actor_alias': body['model'], 'actor_worker_pid': 71}
                def density(**kwargs):
                    observations.append(kwargs)
                    assert kwargs['prompt_ids'] == [1] and kwargs['returned_ids'] == [2]
                    assert kwargs['old_logprobs'] == [-.5] and kwargs['seed'] == body['seed']
                value = cls(run_dir=run, endpoint=endpoint, identity=identity, seed=body['seed'],
                    adapter_directory='/CPU-fake-adapter', terminal_directory=terminal,
                    API_server_pid=72, observer_sha256='original-terminal-source',
                    core=SimpleNamespace(validate_observed_density=density))
                def post(path, payload, timeout=30):
                    assert path == '/tokenize'
                    result = {'tokens': [1], 'count': 1}
                    return result, json.dumps(result)
                def rpc(method, args, path):
                    result = {'armed': True, 'worker_pid': 71, 'engine_request_id': args[0],
                        'all_passed': True, 'raw_neutral': True}
                    capture.namespace['write'](path, {'method': method, 'args': args, 'CPU_fake': True})
                    transport.append(method)
                    return result
                def send(client, actual, *args, **kwargs):
                    sent = json.loads(actual.read()); external = 'chatcmpl-' + sent['request_id']
                    result = {'model': body['model'], 'id': external, 'prompt_token_ids': [1],
                        'choices': [{'index': 0, 'token_ids': [2], 'finish_reason': 'stop', 'stop_reason': None,
                            'message': {'role': 'assistant', 'content': 'CPU fake'},
                            'logprobs': {'content': [{'token': 'token_id:2', 'logprob': -.5}]}}],
                        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}
                    capture.namespace['write'](terminal / (external + '.json'), {
                        'kind': 'e2b_actual_engine_terminal_v1', 'finished': True, 'model': body['model'],
                        'request_id': external, 'engine_request_id': external, 'choice_index': 0,
                        'prompt_token_ids': [1], 'token_ids': [2], 'finish_reason': 'stop', 'stop_reason': None,
                        'API_server_pid': 72, 'observer_source_sha256': 'original-terminal-source',
                        'serving_source_sha256': capture.namespace['SERVING_SHA']})
                    return SimpleNamespace(status_code=200, read=lambda: json.dumps(result).encode())
                value.post, value.rpc, value.original_send = post, rpc, send
                return value, observations, transport
            from e2b_chat_capture_v1 import Capture as old
            value, observations, transport = make(old, 'old-capacity')
            for _ in range(2): value.send(None, request())
            rejected('original_third_request_capacity_failure_reproduced', lambda: value.send(None, request()))
            check('original_failure_keeps_two_calls_only', len(value.rows) == len(observations) == 2)
            value, observations, transport = make(capture.Capture, 'new-capacity')
            for index in range(8):
                value.send(None, request())
                check('actual_original_send_accepts_request_' + str(index + 1),
                    len(value.rows) == len(observations) == index + 1 and not value.active)
            rejected('ninth_request_capacity_rejected', lambda: value.send(None, request()))
            check('eight_unique_sampler_and_terminal_envelopes', len({x['engine_request_id'] for x in value.rows}) == 8
                and len(transport) == 16 and len(list(value.run_dir.glob('chat*.sampler.json'))) == 8)
            neutral, _, _ = make(capture.Capture, 'neutral-guards')
            for name, changes in [('temperature', {'temperature': .5}), ('top_p', {'top_p': .9}),
                ('top_k', {'top_k': 1}), ('wrong_seed', {'seed': 731732}), ('multi_request', {'n': 2}),
                ('streaming', {'stream': True}), ('output_over512', {'max_tokens': 513}),
                ('wrong_alias', {'model': 'foreign'}), ('output_not_integer', {'max_tokens': 512.})]:
                rejected('original_neutral_' + name, lambda changes=changes: neutral.send(None, request({**body, **changes})))
            neutral.active = True
            rejected('original_single_active_guard', lambda: neutral.send(None, request()))
            neutral.active = False
            rejected('original_endpoint_guard', lambda: neutral.send(None,
                Request('POST', 'http://127.0.0.1:18081/v1/chat/completions', content=json.dumps(body).encode())))
            check('guard_failures_create_no_sampler_or_rows', not neutral.rows and not list(neutral.run_dir.glob('chat*')))
            from e2b_public_episode_worker_v2 import prepared as worker
            private = worker()
            packet = {'chat_capture_policy': capture.binding(), 'source_sha256': {
                str(Path(capture.__file__).resolve()): capture.sha(capture.__file__),
                str(capture.SOURCE): capture.SOURCE_SHA,
                str(reader.STEP_COLLECTOR): capture.sha(reader.STEP_COLLECTOR),
                str(HERE / 'e2b_public_episode_worker_v1.py'): capture.sha(HERE / 'e2b_public_episode_worker_v1.py')},
                'rollout_budget': collector.BUDGET}
            directory = root / 'actual-private-source-route'
            route = capture.install_capture(private, packet, directory)
            check('actual_private_worker_run_lookup_is_new_class', private.Capture is capture.Capture
                and private.run.__globals__['Capture'] is capture.Capture)
            rejected('previously_rebound_capture_is_rejected', lambda: capture.install_capture(private, packet, directory))
            record = {'attempt_index': 0, 'diagnostic_limits': {'max_steps': 8, 'max_output_tokens': 512, 'tool_seconds': 30},
                'episode': {'model_calls': 8, 'exit': {'exit_status': 'LimitsExceeded', 'submission': ''}},
                'segments': [{}]*8, 'density_calls': [{}]*8, 'complete_episode_seconds': 90.,
                'environment_reset_id': str(directory), 'direct_source_sha256': {
                    str(reader.STEP_COLLECTOR): packet['source_sha256'][str(reader.STEP_COLLECTOR)],
                    str(reader.CHAT_CAPTURE): reader.CHAT_CAPTURE_SHA, str(route): capture.sha(route)}}
            check('strict_reader_actual_route_and_eight_steps', reader.step_budget(record, packet)['model_calls'] == 8)
            for name, change in [('capacity9', {'max_completed_acting_requests': 9}),
                ('foreign_class', {'declared_class': 'foreign.Capture'}), ('lost_neutral_scope', {'sampler_or_model_arithmetic_changes': True})]:
                bad = copy.deepcopy(packet); bad['chat_capture_policy'].update(change)
                rejected('sealed_policy_' + name, lambda bad=bad: reader.step_budget(record, bad))
            bad = copy.deepcopy(record); bad['direct_source_sha256'].pop(str(reader.CHAT_CAPTURE))
            rejected('missing_actual_capture_source', lambda: reader.step_budget(bad, packet))
            bad = copy.deepcopy(record); bad['episode']['model_calls'] = 9
            rejected('reader_ninth_acting_call', lambda: reader.step_budget(bad, packet))
            bad = copy.deepcopy(record); bad['episode']['exit']['exit_status'] = 'TimeoutError'
            rejected('original_deadline_never_becomes_reward', lambda: reader.step_budget(bad, packet))
            import e2b_offpolicy_parent_eight_request_resume_20261008 as entry
            runtime = entry.prepared()
            check('actual_parent_collector_dispatch_is_private_v2',
                runtime.main.__globals__['_offpolicy_collect'] is collector.collector_run
                and runtime.main.__globals__['__file__'] == str(Path(entry.__file__).resolve())
                and runtime.Parent._collect.__globals__ is runtime.main.__globals__)
    finally:
        if old_httpx is None: sys.modules.pop('httpx', None)
        else: sys.modules['httpx'] = old_httpx
    check('no_framework_network_model_GPU', not any(n in sys.modules for n in ('torch', 'numpy', 'pynvml')))
    output = HERE / 'e2b-grpo-eight-request-resume-20261008-CPU-proof-v1.json'
    result = {'schema': 'e2b_eight_request_capture_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'proof_source_sha256': capture.sha(__file__),
        'source_sha256': {str(Path(module.__file__).resolve()): capture.sha(module.__file__)
            for module in (capture, collector, reader)},
        'original_sampler_model_learner_reward_arithmetic_source_changes': False,
        'CPU_resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic()-began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'framework_imports': [], 'network_HTTP_Docker_model_GPU_calls': 0},
        'limits': 'Explicit CPU transport fakes only; no actual sampler math, real episode, reward variance, deadline feasibility or fullcycle qualification. Original31stepbudget proof/source and all guards reused unchanged.'}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps({'status': 'PASS', 'check_count': len(checks), 'sha256': capture.sha(output), 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
