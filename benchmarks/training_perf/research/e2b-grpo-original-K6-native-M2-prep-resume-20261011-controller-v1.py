"""Default-off original two-ACTING-body native M2 diagnostic controller.

The fresh actor, exact current authority, port and cleanup are owned by the
original root lifecycle. This controller neither starts nor stops a service.
"""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
import urllib.request

HERE = Path(__file__).resolve().parent
OPERANDS = HERE / 'e2b-grpo-original-K6-native-M2-prep-resume-20261011-operands-v1.json'
OPERANDS_SHA = 'eca51b09dca5b32cb10036a66288a3195a5da29a6a4da6b14633a38fc8f01c11'
MODEL = 'e2b-density-sft-nonzero-v1'
GPU = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
CAPTURE = HERE/'e2b_chat_capture_v1.py'
CAPTURE_SHA = '65c1c3e677caaca6e637fc2656e7948475fd5ffe3f7c15bb7bea6139200ab290'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def operands():
    require(OPERANDS.stat().st_size <= 2**21, 'Bounded original source operands')
    data = OPERANDS.read_bytes(); require(sha(data) == OPERANDS_SHA, 'Exact original K6 request operand pin')
    value = json.loads(data); rows = value['records']
    require([r['K6_index'] for r in rows] == [0, 1], 'Exactly original ordered indices0/1')
    for row in rows:
        body = json.loads(row['request_utf8'])
        require(sha(row['request_utf8'].encode()) == row['request_render_sha256']
            and body['seed'] == row['seed'] == 731731 + row['K6_index']
            and body['model'] == MODEL and body['temperature'] == body['top_p'] == 1
            and body['top_k'] == 0 and body['max_tokens'] == 512 and body.get('n', 1) == 1
            and not body.get('stream', False) and body['logprobs'] and body['top_logprobs'] == 0
            and body['return_token_ids'] and body['return_tokens_as_token_ids']
            and row['external_request_id'] == 'chatcmpl-' + body['request_id'], 'Unchanged original native request body')
        require(len(row['prompt_ids']) == 1302 and sha(json.dumps(row['prompt_ids'], separators=(',', ':')).encode()) == row['prompt_ids_sha256']
            and row['task_id'] == 'fastapi_14301'
            and row['historical_environment_reset']['snapshot_sha256'] == 'bd0ceaa0d2060c9d29aea4c863ffb97f3f80776f2a38b36b0a8786d2585aaf7e', 'Original prompt/task/snapshot')
    return rows


def specs(rows, adapter_directory):
    return [dict(K6_index=r['K6_index'], external_request_id=r['external_request_id'],
        prompt_ids_sha256=r['prompt_ids_sha256'], seed=r['seed'], max_steps=512,
        lora_alias=MODEL, lora_directory=adapter_directory) for r in rows]


def original_parse_chat():
    data = CAPTURE.read_bytes(); require(sha(data) == CAPTURE_SHA, 'Original terminal/parser source')
    source = data.decode(); function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'parse_chat')
    namespace = dict(require=require, math=math)
    exec(compile(ast.get_source_segment(source, function), str(CAPTURE), 'exec'), namespace)
    return namespace['parse_chat']


def verify(witness, rows, parsed, terminals, worker_pid):
    require(witness['schema'] == 'e2b_original_K6_native_M2_distribution_witness_v1'
        and witness['worker_pid'] == worker_pid and witness['restored'] is True
        and witness['native_sampler_arithmetic_changed'] is False and witness['B1_fusion_installed'] is False,
        'Native M2 source/restoration contract')
    require(witness['provider_sha256'] == sha((HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-provider-v1.py').read_bytes())
        and witness['original_observer_sha256'] == 'a8a7fe3f143a1fefe20fe6cb8298d417cf51658a877c87a73cfd6d75ee73de22'
        and witness['native_runner_sha256'] == '87c29d08c0bbf66993d8b984811e7325e35e6436242a773feb55ec88f16b2c51',
        'Exact indexed provider and unchanged original observer/native runner')
    requests = witness['requests']; calls = witness['calls']
    require(len(requests) == 2 and [r['K6_index'] for r in requests] == [0, 1]
        and [c['index'] for c in calls] == list(range(len(calls))) and len(calls) <= 1088
        and all(c['native_sampler_called_once'] is True for c in calls), 'Bounded all-row accounting')
    require(len(rows) == len(parsed) == len(terminals) == 2 and calls
        and all(1 <= len(c['rows']) <= 2 and len({r['request_id'] for r in c['rows']}) == len(c['rows']) for c in calls),
        'Exactly two terminals and nonempty distinct native rows')
    represented = [(step['batch_call_index'], step['commit_observation']['request_id'])
        for request in requests for step in request['steps'] + request['discarded_prefill_steps']]
    require(len(represented) == len(set(represented)) and set(represented) ==
        {(call['index'], row['request_id']) for call in calls for row in call['rows']},
        'Every global native sampler row accounted exactly once')
    for admitted, actual, response, terminal in zip(rows, requests, parsed, terminals):
        prompt, returned, scores = original_parse_chat()(json.loads(admitted['request_utf8']), response, terminal)
        require(response['id'] == terminal['request_id'] == actual['external_request_id'] == admitted['external_request_id']
            and terminal['finished'] is True and terminal['choice_index'] == 0
            and terminal['engine_request_id'] == actual['external_request_id']
            and actual['internal_request_id'].startswith(actual['external_request_id'] + '-')
            and prompt == admitted['prompt_ids'], 'Actual original HTTP/native terminal/prompt join')
        tokens = terminal['token_ids']; steps = actual['steps']; discarded = actual['discarded_prefill_steps']
        require(0 < len(tokens) == len(steps) <= 512 and len(discarded) <= 32
            and [s['sampled_token_id'] for s in steps] == tokens
            and [s['action_index'] for s in steps] == list(range(len(steps))), 'Natural returned committed tokens')
        require(tokens == returned and all(math.isfinite(s['sampling_logprob']) and s['sampling_logprob'] <= 0
            and abs(s['raw_model_logprob']-score) <= 1e-6 and abs(s['sampling_logprob']-score) <= 1e-6
            for s, score in zip(steps, scores)), 'Original actual raw/q/HTTP selected scores')
        require(sorted(s['sampler_call_index'] for s in steps + discarded) == list(range(len(steps) + len(discarded))),
            'Every per-request sampled call accounted')
        for is_discarded, records in ((False, steps), (True, discarded)):
            for step in records:
                commit = step['commit_observation']; batch = calls[step['batch_call_index']]
                require(step['passed'] is True and step['actual_sampling_seed'] == admitted['seed']
                    and step['prompt_ids_sha256'] == admitted['prompt_ids_sha256']
                    and step['lora_id'] == 1 and step['lora_alias'] == MODEL
                    and commit['request_id'] == actual['internal_request_id']
                    and commit['discard'] is is_discarded and commit in batch['rows']
                    and all(step[k]['initial_seed'] == admitted['seed'] and step[k]['state_bytes'] > 0 for k in ('RNG_before', 'RNG_after')),
                    'Request-indexed q/RNG/commit/source ledger')
    observed = any(len(c['rows']) == 2 and all(r['decode'] and not r['discard'] for r in c['rows']) for c in calls)
    require(witness['actual_simultaneous_committed_decode'] is observed, 'Actual M2 geometry is measured, not assumed')
    return dict(two_original_requests_completed=True, actual_simultaneous_committed_decode=observed,
        native_M2_progress_screen_passed=observed, whole_cycle=False, numerical_qualified=False,
        training_quality_qualified=False, performance_comparable=False)


def permit_gate(permit, rows):
    require(permit['schema'] == 'e2b_original_K6_native_M2_root_diagnostic_permit_v1'
        and permit['root_authorized_native_M2'] is True and permit['fresh_owned_actor_admitted'] is True
        and permit['source_review_passed'] is True and permit['leases_owned'] is True,
        'Separately reviewed fresh native M2 authority')
    require(permit['endpoint'] == 'http://127.0.0.1:18080' and permit['GPU_UUID'] == GPU
        and permit['actor_alias'] == MODEL and permit['max_num_seqs'] == 6
        and permit['enforce_eager'] is True and permit['classic_runner'] is True
        and permit['async_scheduling'] is False and permit['B1_fusion_installed'] is False
        and permit['graph_capture_sizes'] == [] and permit['request_render_sha256'] == [r['request_render_sha256'] for r in rows],
        'Exact native eager cohort and original rendered requests')
    for key in ('independent_source_review', 'fresh_actor_authority', 'original_model_adapter_identity',
        'current_interpreter_identity', 'owned_actor_lifecycle', 'cost', 'source_manifest'):
        ref = permit[key]
        require(type(ref) is dict and set(ref) >= {'path', 'bytes', 'sha256'} and ref['bytes'] > 0 and len(ref['sha256']) == 64,
            'Mandatory external root gate ' + key)
    require(type(permit['worker_pid']) is int and permit['worker_pid'] > 0
        and permit['controller_wall_seconds'] == 120 and permit['report_bytes_max'] == 16*2**20,
        'Literal bounded controller/current worker')


def run(permit, *, transport=None):
    rows = operands(); permit_gate(permit, rows)
    output = Path(permit['output']); require(output.is_absolute(), 'Absolute fresh output')
    output.mkdir(parents=True, exist_ok=False)
    endpoint = permit['endpoint']
    def post(path, value, raw=False):
        data = value.encode() if raw else json.dumps(value, separators=(',', ':')).encode()
        request = urllib.request.Request(endpoint + path, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=90) as response:
            result = response.read(16*2**20 + 1)
            require(response.status == 200 and len(result) <= 16*2**20, 'Bounded local original response')
        return json.loads(result)
    post = transport or post
    rpc = lambda method, args: post('/collective_rpc', dict(method=method, args=args))['results'][0]
    began = time.monotonic(); armed = False
    try:
        head = rpc('e2b_native_m2_head', [])
        require(head['worker_pid'] == permit['worker_pid'] and head['CUDA_VISIBLE_DEVICES'] == GPU
            and head['native_M2']['provider_sha256'] == permit['provider_sha256'], 'Actual fresh worker/provider identity')
        tokenized = [post('/tokenize', {k: json.loads(r['request_utf8'])[k] for k in ('model', 'messages', 'tools')}) for r in rows]
        require(all(t['tokens'] == r['prompt_ids'] and t['count'] == len(r['prompt_ids']) for t, r in zip(tokenized, rows)),
            'Actual unchanged original tokenizer results')
        result = rpc('e2b_begin_m2_distribution_witness', [specs(rows, permit['adapter_directory'])])
        require(result['armed'] is True and result['worker_pid'] == permit['worker_pid'], 'Actual two-request witness armed')
        armed = True
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(post, '/v1/chat/completions', row['request_utf8'], True) for row in rows]
            responses = [future.result(timeout=100) for future in futures]
        witness = rpc('e2b_take_m2_distribution_witness', [[r['external_request_id'] for r in rows]])
        armed = False
        terminal_dir = Path(permit['terminal_directory'])
        terminals = []
        for row in rows:
            path = terminal_dir/(row['external_request_id'] + '.json')
            require(path.stat().st_size <= 2**21, 'Bounded native terminal metadata')
            terminals.append(json.loads(path.read_bytes()))
        decision = verify(witness, rows, responses, terminals, permit['worker_pid'])
        report = dict(schema='e2b_original_K6_native_M2_progress_screen_v1', head=head, witness=witness,
            HTTP=responses, native_terminals=terminals, decision=decision,
            controller_wall_seconds=time.monotonic()-began, observer_overhead_included=True)
        require(report['controller_wall_seconds'] < 120, 'Bounded native diagnostic interval')
        data = (json.dumps(report, allow_nan=False) + '\n').encode()
        require(len(data) <= 16*2**20, 'Aggregate diagnostic report cap')
        with (output/'report.json').open('xb') as stream: stream.write(data)
        return decision
    except BaseException as exc:
        with (output/'failure.json').open('x') as stream:
            json.dump(dict(error=type(exc).__name__ + ': ' + str(exc), whole_cycle=False,
                quality_qualified=False, cleanup_owned_by_original_root_lifecycle=True), stream)
        raise
    finally:
        if armed:
            try:
                rpc('e2b_take_m2_distribution_witness', [[r['external_request_id'] for r in rows]])
            except BaseException as exc:
                with (output/'failed-disarm.json').open('x') as stream:
                    json.dump(dict(error=repr(exc), cleanup_still_owned_by_original_root_lifecycle=True), stream)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true'); parser.add_argument('--root-permit')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(status='DEFAULT_OFF_NATIVE_M2_PREPARED', actual_calls=0))); return
    require(args.root_permit is not None and Path(args.root_permit).is_absolute(), 'Exact absolute root permit')
    path = Path(args.root_permit); require(path.stat().st_size <= 2**21, 'Bounded root permit')
    run(json.loads(path.read_bytes()))


if __name__ == '__main__':
    main()
