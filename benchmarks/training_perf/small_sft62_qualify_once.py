"""One bounded qualification chain after the named600 run; no automatic retries."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import small_sft62_continue_once as shared

ROOT, HELPERS, OUTPUT, QUEUE = shared.ROOT, shared.HELPERS, shared.OUTPUT, shared.QUEUE


def enqueue(manifest_name, evidence):
    path = OUTPUT/manifest_name
    job = shared.read(path)
    for name, expected in job['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('Prepared source pin changed; no job admitted: '+name)
    for name in evidence:
        job['source_sha256'][str(name)] = hashlib.sha256(name.read_bytes()).hexdigest()
    status = shared.read(QUEUE/'status.json')
    if status.get('paused'):
        raise ValueError('A newer queue pause is active; do not resume it implicitly')
    shared.write(OUTPUT/(job['label']+'-enqueue-status.json'), status)
    shared.write(path, job)
    subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'), str(HELPERS/'gpu_queue.py'),
        'enqueue', str(path)], check=True)
    return QUEUE/'jobs'/job['label']


def verify_actual(directory):
    receipt = shared.read(directory/'receipt.json')
    if receipt.get('exit_code') != 0:
        raise ValueError('Actual-input FP32 worker failed; no quality job admitted')
    output = directory/'worker'
    result = shared.read(output/'result.json')
    if not result['diagnostic_timing'] or result['measured_loop']['updates'] != 1:
        raise ValueError('Exactly one diagnostic update required')
    ranks, comparisons, coordinates = [], 0, 0
    for rank in range(6):
        cache = shared.read(output/f'rank{rank}.int8-forward-cache.json')
        checks = cache['checks']
        if not cache['diagnostic'] or not checks or {c['width'] for c in checks} != {6144,12288}:
            raise ValueError('Both actual narrow and wide MLP verification paths required')
        for check in checks:
            if not check['passed'] or set(check['comparisons']) != {'native','candidate'}:
                raise ValueError('Both actual candidate and native FP32 comparisons required')
            for value in check['comparisons'].values():
                if (not value['finite'] or not value['passed']
                        or value['relative_L2'] is None or value['relative_L2'] > .02
                        or value['max_error_over_reference_peak'] is None
                        or value['max_error_over_reference_peak'] > .20):
                    raise ValueError('Original FP32 .02/.20 gradient gate failed')
                comparisons += 1
                coordinates += math.prod(check['shape'])
        resource = shared.read(output/f'rank{rank}.compressed-attention.json')
        if (not resource['passed'] or resource['external_after_close']['verified_compressed_allocations'] != 8
                or resource['external_after_close']['live_bytes'] != 0
                or resource['external_after_close']['cleanup_errors'] != 0
                or resource['torch_allocator']['num_alloc_retries'] != 0
                or resource['torch_allocator']['num_ooms'] != 0):
            raise ValueError('Original external/Torch memory and cleanup gate failed')
        ranks.append(dict(rank=rank, checks=len(checks), widths=[6144,12288], resource_pass=True))
    states = [shared.read(output/f'rank{rank}.training-state.json') for rank in range(6)]
    if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
        raise ValueError('All400 finite state replicas required')
    forbidden = list(output.rglob('*.training-state.safetensors')) + list(output.rglob('adapters.full.safetensors'))
    if forbidden:
        raise ValueError('Model binary export policy violated')
    report = dict(passed=True, comparisons=comparisons, coordinates=coordinates, ranks=ranks,
        finite_replica_state_tensors=400, model_binary_disk_exports=0,
        scope='Fresh actual masked32K MLP VJPs against original represented-input FP32, both GPU classes and full original quotas; performance/attention/quality evidence remain separate')
    shared.write(OUTPUT/'actual_FP32_closed_v1.json', report)
    return report


def main(sustained_label='small-sft62-sustained600-20261019-v1', state_name='qualification_once_v1.json'):
    deadline = time.monotonic()+10800
    path = OUTPUT/state_name
    state = dict(pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        phase='waiting_sustained600', strict_milestone_qualified=False,
        purpose='One no-retry chain:600throughput gate, fresh actualFP32 gate, CPU protocol gate, matched17 two-seed quality and cold-job cost')
    shared.write(path, state)
    try:
        sustained = QUEUE/'jobs'/sustained_label
        # The prior one-shot enqueues this only after its original CPU closure passes.
        lib = shared.ctypes.CDLL(None, use_errno=True)
        descriptor = lib.inotify_init1(0x800 | 0x80000)
        if descriptor < 0:
            raise OSError(shared.ctypes.get_errno(), 'inotify_init1')
        try:
            for directory in (QUEUE/'jobs', OUTPUT):
                if lib.inotify_add_watch(descriptor, str(directory).encode(), 0x100 | 0x80 | 0x8) < 0:
                    raise OSError(shared.ctypes.get_errno(), 'inotify_add_watch')
            while not sustained.exists():
                continuation = shared.read(OUTPUT/'continuation_once_v1.json')
                if continuation['phase'] == 'stopped':
                    raise ValueError('600 continuation stopped: '+continuation.get('error','unknown'))
                if time.monotonic() >= deadline:
                    raise TimeoutError('Bounded600 admission wait expired')
                shared.select.select([descriptor], [], [], min(45,deadline-time.monotonic()))
                try:
                    os.read(descriptor,65536)
                except BlockingIOError:
                    pass
        finally:
            os.close(descriptor)
        receipt = shared.wait_receipt(sustained, deadline)
        if receipt.get('exit_code') != 0:
            raise ValueError('Sustained600 worker failed; no expensive qualification admitted')
        throughput = sustained/'worker/throughput-energy-readout.json'
        result = shared.read(throughput)
        if not result.get('throughput_all_windows_over_62_pct'):
            raise ValueError('600 or a minute did not exceed62percent useful MFU; stop and inspect measured bottleneck')
        state.update(phase='actual_FP32', sustained_throughput_over62=True)
        shared.write(path, state)
        actual = enqueue('actual_FP32_manifest_v1.json', [sustained/'receipt.json',throughput])
        shared.wait_receipt(actual, deadline)
        verify_actual(actual)
        protocol = QUEUE/'jobs/small-sft62-pair-state-CPU-20261019-v1'
        receipt = shared.wait_receipt(protocol, deadline)
        if receipt.get('exit_code') != 0 or not shared.read(protocol/'worker/result.json').get('passed'):
            raise ValueError('Anonymous-state/seed CPU gate failed; no matched quality GPU job admitted')
        state.update(phase='matched17_quality', actual_FP32_passed=True, CPU_protocol_passed=True)
        shared.write(path, state)
        pair = enqueue('matched17_pair_manifest_v1.json', [sustained/'receipt.json',throughput,
            actual/'receipt.json',OUTPUT/'actual_FP32_closed_v1.json',protocol/'receipt.json',protocol/'worker/result.json'])
        receipt = shared.wait_receipt(pair, deadline)
        if receipt.get('exit_code') != 0 or not shared.read(pair/'worker/result.json').get('passed'):
            raise ValueError('Matched17 quality/cost job failed; preserve evidence and do not promote')
        state.update(phase='terminal', matched17_two_seed_passed=True,
            pair_result=str(pair/'worker/result.json'),
            missing_evidence=['Same-window hardware DRAM/PCIe byte-counter permission/measurement'],
            finished_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
    except BaseException as error:
        state.update(phase='stopped', error=repr(error), stopped_utc=datetime.now(timezone.utc).isoformat())
        shared.write(path, state)
        raise


if __name__ == '__main__':
    main()
