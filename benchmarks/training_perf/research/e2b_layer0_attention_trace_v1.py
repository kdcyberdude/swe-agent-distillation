"""One actual layer0 cached attention capture and same-input eager; no native reload."""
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

from e2b_actor_density_v1 import (ROOT, LAB, UUIDS, require, sha, write, inherited_leases,
    child_caps, stop_owned, clean_env, sample, parse_response, comparisons)
from e2b_actor_density_v6 import packet_gate, terminal_witness, validate_head_witness
from e2b_owner_snapshot_v1 import check_owners


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--packet', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    packet = json.loads(args.packet.read_text()); original = packet['original_packet']; packet_gate(original)
    for path, digest in packet['source_sha256'].items(): require(sha(path) == digest, 'Frozen source changed: ' + path)
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == UUIDS[0], 'Only physicalGPU0 visible')
    cores = sorted(os.sched_getaffinity(0)); require(len(cores) == 8, 'Exactly eight queue CPU cores required')
    fds = inherited_leases((0,)); parent = os.getpid(); ctypes.CDLL(None).prctl(36, 1, 0, 0, 0)
    output = args.output; output.mkdir(exist_ok=True); process = None; started = time.monotonic()
    baseline = sample(LAB)
    record = {'schema': 'e2b_actual_layer0_attention_inputs_trace_v1', 'status': 'starting', 'source_sha256': packet['source_sha256'],
        'CPU_affinity': cores, 'gpus': [0], 'GPU6_excluded': True, 'native_model_reloaded': False,
        'baseline_resource_snapshot': baseline, 'peak_RSS_bytes': 0, 'peak_added_GPU_memory_mib': 0,
        'original_density_thresholds': original['thresholds'], 'training_or_reward_steps': 0}
    def gate():
        require(time.monotonic() - started <= 80, 'Decode diagnostic80s inner budget exceeded')
        snapshot, processes = check_owners(parent, (0,), baseline, output)
        require(not snapshot['active_lab_jobs'], 'Lab admission changed')
        rss = sum(p['rss'] for p in processes.values()); added = snapshot['gpus'][0]['memory_mib'] - baseline['gpus'][0]['memory_mib']
        record['peak_RSS_bytes'] = max(record['peak_RSS_bytes'], rss)
        record['peak_added_GPU_memory_mib'] = max(record['peak_added_GPU_memory_mib'], added)
        require(rss <= 32 * 2**30 and added <= 30000, 'Decode declared RAM/VRAM budget exceeded')
        for pid in processes:
            for task in Path(f'/proc/{pid}/task').glob('*'):
                try: require(os.sched_getaffinity(int(task.name)).issubset(cores), 'Owned thread escaped CPU lease')
                except ProcessLookupError: pass
    def http(path, body=None, timeout=5):
        gate(); base = original['actor']['endpoint'].removesuffix('/v1') if path == '/collective_rpc' else original['actor']['endpoint']
        request = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
            headers={'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode(); return json.loads(raw), raw
        except urllib.error.HTTPError as error:
            raw = error.read().decode(errors='replace')
            write(output / f'http-error-{len(list(output.glob("http-error-*.json")))}.json',
                {'path': path, 'request': body, 'status': error.code, 'response_utf8': raw,
                 'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
            raise
    def rpc(method, arguments, name):
        value, raw = http('/collective_rpc', {'method': method, 'args': arguments, 'kwargs': {}, 'timeout': 20}, 25)
        write(output / (name + '.json'), {'method': method, 'args': arguments, 'response_utf8': raw,
            'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
        require(len(value['results']) == 1 and isinstance(value['results'][0], dict), 'TP1 RPC differs')
        return value['results'][0]
    signal.signal(signal.SIGTERM, lambda sig, frame: (_ for _ in ()).throw(RuntimeError('Root stopped diagnostic')))
    try:
        gate(); argv = original['actor']['argv'] + packet['actor_overrides']
        adapter = original['adapter']; argv += ['--lora-modules', adapter['alias'] + '=' + adapter['directory']]
        env = {**clean_env(), **original['actor']['environment'], **original['actor_extra_environment'],
            'PYTHONDONTWRITEBYTECODE': '1'}
        with (output / 'actor.log').open('x') as log:
            process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=fds,
                start_new_session=True, preexec_fn=lambda: child_caps(cores, parent))
            record['actor_pid'] = process.pid; record['actor_argv'] = argv
            while True:
                require(process.poll() is None and time.monotonic() - started <= 65, 'Actor readiness failed')
                try: models, raw = http('/models', timeout=2)
                except (urllib.error.URLError, TimeoutError): time.sleep(.2); continue
                break
            write(output / 'models.json', models); record['ready_seconds'] = time.monotonic() - started
            head = validate_head_witness(rpc('e2b_cycle_runtime_witness_v1', [], 'realized-head'), original)
            request = packet['request']; external = 'cmpl-' + request['request_id'] + '-0'
            arm = rpc('e2b_begin_distribution_witness', [external, packet['prompt_ids_sha256'], '', '', 32], 'sampler-arm')
            body_arm = rpc('e2b_begin_attention_inputs', [external, json.dumps(request['prompt']),
                json.dumps(packet['expected_generated_ids']), str(output)], 'body-arm')
            require(body_arm['worker_pid'] == arm['worker_pid'] == head['worker_pid']
                and body_arm['head_weight_sha256'] == packet['common_resident_head_sha256'], 'Common actual head/worker differs')
            response, raw = http('/completions', request, timeout=15); parsed = parse_response(request, response)
            write(output / 'sample.json', {'request': request, 'response_utf8': raw,
                'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
            require(parsed['generated_token_ids'] == packet['expected_generated_ids'], 'Actual regenerated IDs differ')
            witness = rpc('e2b_take_distribution_witness', [external], 'sampler')
            record['terminal'] = terminal_witness(request, parsed, witness, arm)
            record['body_witness'] = rpc('e2b_take_attention_inputs', [external], 'body-witness')
            record['decoded_vs_retained_native'] = comparisons(parsed['raw_generated_logprobs'], packet['native_scores'])
            record['decoded_vs_original_V6'] = comparisons(parsed['raw_generated_logprobs'], packet['original_decoded_scores'])
            record['realized_head_after'] = validate_head_witness(rpc('e2b_cycle_runtime_witness_v1', [], 'realized-head-after'), original, head['worker_pid'])
            gate(); record['status'] = 'CAPTURE_COMPLETE_DENSITY_GATE_RETAINED'
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        record['stopped_owned_processes'] = stop_owned((process,))
        record['worker_wall_seconds'] = time.monotonic() - started
        record['final_resource_snapshot'] = sample(LAB)
        record['scope'] = 'One same32-ID layer0 cached attention inputs/runtime/eager localization; forward-only, unchanged density/objective, no native model reload/training/admission'
        write(output / 'decode-trace.json', record)
    print(json.dumps({'status': record['status'], 'output': str(output / 'decode-trace.json')}))
    raise SystemExit(0 if record['status'] == 'CAPTURE_COMPLETE_DENSITY_GATE_RETAINED' else 1)


if __name__ == '__main__': main()
