"""Bounded fixed V5 echo: actual actor body/head versus same-ID native body."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.error
import urllib.request

from e2b_actor_density_v1 import (HERE, ROOT, LAB, UUIDS, sample, require, sha, write,
    load_module, inherited_leases, child_caps, tree, stop_owned, clean_env, packet_gate)
from e2b_actor_body_witness_v3 import Recorder, ids_sha, weight_sha


def retain_http_error(output, path, body, error):
    raw = error.read().decode('utf-8', errors='replace')
    destination = output / f'http-error-{len(list(output.glob("http-error-*.json")))}.json'
    write(destination, {'path': path, 'request': body, 'status': error.code,
        'reason': str(error.reason), 'response_utf8': raw,
        'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})


def echo_parse(body, response):
    require(response['model'] == body['model'] and len(response['choices']) == 1, 'Fixed echo alias/choice mismatch')
    choice = response['choices'][0]; logs = choice['logprobs']; ids = body['prompt']
    require(choice['prompt_token_ids'] == ids and logs['tokens'] == [f'token_id:{i}' for i in ids]
            and len(logs['token_logprobs']) == len(ids) and logs['token_logprobs'][0] is None,
            'Fixed echo token/score alignment mismatch')
    require(response['usage']['prompt_tokens'] == len(ids) and response['usage']['completion_tokens'] == 1,
            'Installed echo-without-generation internal step/count differs')
    require(len(choice['prompt_logprobs']) == len(ids), 'Actual prompt scores absent')
    for position in range(1, len(ids)):
        actual = choice['prompt_logprobs'][position][str(ids[position])]['logprob']
        require(abs(actual - logs['token_logprobs'][position]) <= 1e-6, 'Independent prompt score differs')
    return logs['token_logprobs']


def metrics(a, b):
    import torch
    require(a.shape == b.shape and a.dtype == b.dtype, 'Common boundary shape/dtype differs')
    x, y = a.double(), b.double(); delta = x - y
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'unequal_elements': int(a.ne(b).sum()),
        'raw_bytes_exact': torch.equal(a.view(torch.uint8), b.view(torch.uint8)),
        'relative_l2': float(delta.norm() / y.norm()), 'max_abs': float(delta.abs().max()),
        'reference_rms': float(y.square().mean().sqrt())}


def learner(packet, output):
    import torch
    from safetensors.torch import load_file, save_file
    require(os.environ['CUDA_VISIBLE_DEVICES'] == UUIDS[2] and torch.cuda.device_count() == 1, 'PhysicalGPU2 only')
    torch.set_num_threads(4); torch.cuda.set_device(0)
    native = load_module(HERE / 'e2b_grpo_native_v3.py', '_body_trace_native')
    witness = json.loads((output / 'actor-body-witness.json').read_text())
    require(sha(witness['array_path']) == witness['array_sha256'], 'Actual actor capture changed')
    actor = load_file(witness['array_path'], device='cpu')
    policy = native.make_policy(device='cuda:0'); policy.eval()
    flags = [getattr(owner, key) for owner, key in native.PRECISION_FLAGS]
    require(weight_sha(policy.lm_head.weight) == witness['head_weight_sha256'], 'Resident actor/native BF16 head weights differ')
    recorder = Recorder(123, 121, require_cuda=True); recorder.install(policy.text_model)
    with torch.no_grad():
        hidden = policy(torch.tensor(packet['fixed_case']['segment']['input_ids'], device='cuda').unsqueeze(0)).squeeze(0)
    recorder.close()
    require([getattr(owner, key) for owner, key in native.PRECISION_FLAGS] == flags, 'Body flags changed')
    require(torch.equal(recorder.arrays['layer0.input_norm.W'].view(torch.uint8), actor['layer0.input_norm.W'].view(torch.uint8))
            and torch.equal(recorder.arrays['final_norm.W'].view(torch.uint8), actor['final_norm.W'].view(torch.uint8)),
            'Actual represented common norm weights differ')
    ordered = ['layer0.input_norm.X', 'layer0.input_norm.Y'] + [f'layer{i}.Y' for i in range(35)] + ['final_norm.X', 'final_norm.Y']
    comparisons = [{'name': name, **metrics(recorder.arrays[name], actor[name])} for name in ordered]
    position, token = 121, packet['fixed_case']['segment']['input_ids'][122]
    incoming_head = [c for c in witness['head_calls'] if c['outlier_matches']]
    require(len(incoming_head) == 1, 'Outlier head call missing/ambiguous')
    call = incoming_head[0]; actor_states = actor[call['key'] + '.X'].to(device='cuda')
    actor_raw = actor[call['key'] + '.outlier_raw_logits']; row = call['outlier_matches'][0]
    cap = policy.config.final_logit_softcapping
    require(cap == 30.0 and hidden.dtype == torch.bfloat16, 'Native head/represented body differs')
    heads = []
    for strict in (False, True):
        if strict:
            with native.strict_head_math(): logits = torch.mm(actor_states, policy.lm_head.weight.t(), out_dtype=torch.float32)
        else:
            logits = torch.mm(actor_states, policy.lm_head.weight.t(), out_dtype=torch.float32)
        raw = logits[row].float().cpu(); recorder.arrays['same_actor_hidden.' + ('strict' if strict else 'default') + '.raw'] = raw
        scores = torch.log_softmax(torch.tanh(logits[row] / cap) * cap, -1)
        score = float(scores[token]); delta = raw.double() - actor_raw.double()
        actor_lp = packet['actual_echo_scores'][122]
        heads.append({'strict_head_controls': strict, 'same_represented_actor_hidden': True,
            'actual_actor_head_M': call['rows'], 'target_token': token, 'score': score,
            'actual_actor_echo_score': actor_lp, 'abs_logprob_error': abs(score - actor_lp),
            'head_only_gate_max_abs_logprob_error': .005, 'head_only_gate_passed': abs(score - actor_lp) <= .005,
            'raw_logits_max_abs_difference': float(delta.abs().max()),
            'raw_logits_relative_l2': float(delta.norm() / actor_raw.double().norm())})
        del logits, scores
    with torch.no_grad():
        native_raw = native.ScopedFrozenHead.apply(hidden[position:position + 1], policy.lm_head.weight)
        native_lp = float(torch.log_softmax(torch.tanh(native_raw / cap) * cap, -1)[0, token])
    require([getattr(owner, key) for owner, key in native.PRECISION_FLAGS] == flags, 'Head controls escaped to body')
    require(not (output / 'native-body.safetensors').exists(), 'Create-only native proof required')
    save_file(recorder.arrays, str(output / 'native-body.safetensors'))
    torch.cuda.synchronize()
    write(output / 'native-body.json', {'kind': 'e2b_actual_body_head_localization_v1', 'body_flags': flags,
        'head_weight_sha256': witness['head_weight_sha256'], 'body_boundaries': comparisons,
        'first_observed_body_difference': next((c for c in comparisons if not c['raw_bytes_exact']), None),
        'same_actor_hidden_head_comparisons': heads, 'native_M1_outlier_logprob': native_lp,
        'original_native_M32_outlier_logprob': packet['fixed_native_score'],
        'native_M1_vs_retained_M32_abs': abs(native_lp - packet['fixed_native_score']),
        'actual_actor_echo_logprob': packet['actual_echo_scores'][122], 'predictor_position': 121, 'target_token': token,
        'native_array_sha256': sha(output / 'native-body.safetensors'),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
        'training_steps': 0, 'body_math_changed': False, 'density_gate_changed': False,
        'quality_or_full_GRPO_cycle': 'UNMEASURED'})


def controller(packet, output):
    packet_gate(packet)
    require(os.environ['CUDA_VISIBLE_DEVICES'] == ','.join(UUIDS[i] for i in (0, 2)), 'ExactGPU0/2 queue exposure required')
    require(set(range(12)).issubset(os.sched_getaffinity(0)), 'CPU0–11 assignment required')
    fds = inherited_leases((0, 2)); os.sched_setaffinity(0, packet['learner_cores'])
    parent = os.getpid(); ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    output.mkdir(exist_ok=True); start = time.monotonic(); process = native_process = None
    record = {'kind': 'e2b_actual_fixed_echo_body_head_trace_v3', 'status': 'starting', 'gpus': [0, 2],
        'sources': packet['source_sha256'], 'sequential_actor_then_native': True, 'GPU6_excluded': True,
        'peak_resources': {'aggregate_RSS_bytes': 0, 'added_GPU_memory_mib': {'0': 0, '2': 0}}}
    baseline = sample(LAB); record['baseline_resource_snapshot'] = baseline
    def gate():
        require(time.monotonic() - start <= 110, 'Fixed trace inner110s budget exceeded')
        processes = tree(parent); rss = sum(row['rss'] for row in processes.values())
        record['peak_resources']['aggregate_RSS_bytes'] = max(record['peak_resources']['aggregate_RSS_bytes'], rss)
        require(rss <= 48 * 2 ** 30, 'Aggregate48GiB host cap exceeded')
        snapshot = sample(LAB); require(not snapshot['active_lab_jobs'], 'Lab admission changed')
        roles = {parent: packet['learner_cores']}
        for child, cores in ((process, packet['server_cores']), (native_process, packet['learner_cores'])):
            if child:
                roles.update({pid: cores for pid in tree(child.pid)})
        for pid in processes:
            for thread in Path(f'/proc/{pid}/task').glob('*'):
                try: require(os.sched_getaffinity(int(thread.name)).issubset(roles.get(pid, list(range(12)))), 'Thread escaped CPU partition')
                except ProcessLookupError: pass
        for i, cap in ((0, 30000), (2, 22528)):
            added = snapshot['gpus'][i]['memory_mib'] - baseline['gpus'][i]['memory_mib']
            record['peak_resources']['added_GPU_memory_mib'][str(i)] = max(record['peak_resources']['added_GPU_memory_mib'][str(i)], added)
            require(added <= cap, 'GPU memory cap exceeded')
            allowed_graphics = {o['pid'] for o in baseline['gpus'][i]['owners'] if o['type'] == 'G'}
            require(all(o['pid'] in processes or (o['type'] == 'G' and o['pid'] in allowed_graphics)
                for o in snapshot['gpus'][i]['owners']), 'Foreign GPU owner appeared')
    def http(path, body=None, timeout=10):
        gate(); endpoint = packet['actor']['endpoint'].removesuffix('/v1') if path == '/collective_rpc' else packet['actor']['endpoint']
        request = urllib.request.Request(endpoint + path, data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode(); return json.loads(raw), raw
        except urllib.error.HTTPError as error:
            retain_http_error(output, path, body, error)
            raise
    def rpc(method, args, filename):
        response, raw = http('/collective_rpc', {'method': method, 'args': [str(a) for a in args], 'kwargs': {}, 'timeout': 30}, 35)
        write(output / filename, {'method': method, 'args': args, 'response_utf8': raw, 'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
        require(len(response['results']) == 1, 'Actual TP1 RPC differs'); return response['results'][0]
    signal.signal(signal.SIGTERM, lambda sig, frame: (_ for _ in ()).throw(RuntimeError('Root terminated diagnostic')))
    try:
        gate(); argv = packet['actor']['argv'] + packet['actor_overrides']
        env = {**clean_env(), **packet['actor']['environment'], **packet['actor_extra_environment'], 'PYTHONDONTWRITEBYTECODE': '1'}
        with (output / 'actor.log').open('x') as log:
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=fds,
                start_new_session=True, preexec_fn=lambda: child_caps(packet['server_cores'], parent))
            record['actor_pid'] = process.pid; record['actor_argv'] = argv
            while True:
                require(process.poll() is None and time.monotonic() - start <= 65, 'Actor readiness failed/budget exceeded')
                try: models, raw = http('/models', timeout=2)
                except (urllib.error.URLError, TimeoutError): time.sleep(.2); continue
                break
            require('gemma-4-E2B-it' in {m['id'] for m in models['data']}, 'Actual base alias absent')
            record['actor_ready_seconds'] = time.monotonic() - start
            body = packet['fixed_echo_request']; external = 'cmpl-' + body['request_id'] + '-0'
            armed = rpc('e2b_begin_body_witness', [external, json.dumps(body['prompt']), str(output), 121], 'actor-arm.json')
            require(armed['armed'] and armed['actual_head_dtype'] == 'torch.float32', 'Actual realized actor head differs')
            response, raw = http('/completions', body, timeout=30); scores = echo_parse(body, response)
            require(response['id'] + '-0' == external, 'Actual echo response identity changed')
            write(output / 'fixed-echo.json', {'request': body, 'response_utf8': raw, 'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
            witness = rpc('e2b_take_body_witness', [external], 'actor-take.json')
            require(witness['worker_pid'] == armed['worker_pid'] and witness['input_ids_sha256'] == ids_sha(body['prompt'])
                and witness['CUDA_VISIBLE_DEVICES'] == UUIDS[0], 'Actual fixed body request/PID/UUID differs')
            write(output / 'actor-body-witness.json', witness)
        record['actor_stopped_before_native'] = stop_owned((process,)); process = None
        gate(); child_packet = {**packet, 'actual_echo_scores': scores}
        write(output / 'native-packet.json', child_packet)
        env = {**clean_env(), 'CUDA_VISIBLE_DEVICES': UUIDS[2], 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
            'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'}
        command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()), '--learner',
            '--packet', str(output / 'native-packet.json'), '--output', str(output)]
        with (output / 'native.log').open('x') as log:
            native_process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=fds,
                start_new_session=True, preexec_fn=lambda: child_caps(packet['learner_cores'], parent))
            while native_process.poll() is None: gate(); time.sleep(.2)
            require(native_process.returncode == 0, 'Native body/head diagnostic failed')
        record['native'] = json.loads((output / 'native-body.json').read_text()); record['status'] = 'BODY_HEAD_LOCALIZED_DIAGNOSTIC_ONLY'
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        record['stopped_owned_processes'] = stop_owned((native_process, process)); record['wall_seconds'] = time.monotonic() - start
        record['final_resource_snapshot'] = sample(LAB); record['body_math_changed'] = False
        record['scope'] = 'Fixed prefill source-bound body/head comparison. Echo0 internally discards one engine step; no generated action, reward, adapter reload, optimizer update or quality claim.'
        write(output / 'body-trace.json', record)
    return 0 if record['status'] == 'BODY_HEAD_LOCALIZED_DIAGNOSTIC_ONLY' else 1


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); parser.add_argument('--learner', action='store_true')
    args = parser.parse_args(); packet = json.loads(args.packet.read_text()); packet_gate(packet)
    if args.learner: learner(packet, args.output)
    else: raise SystemExit(controller(packet, args.output))


if __name__ == '__main__': main()
