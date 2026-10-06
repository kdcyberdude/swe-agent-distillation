"""ROOT-owned fixed-six synthetic attention experiment; default is CPU dry."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sys
import time

import launch_context32k13_parent_v1 as c
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as closure

R, G, p, lease = c.R, c.G, c.p, c.lease
sys.path.insert(0, str(G / 'adapters'))
import V8_thirtytwo_stream_fixed_six_async_v1 as leaf

O = G / 'experiments' / leaf.IDENT
READY = G / 'reports/ROOT_V8_thirtytwo_stream_six_async_v1_CPU_preparation.json'
READY_SHA = None
PEER, PEER_SHA, PRECEDING_SHA = None, None, None
PRECEDING = G / 'experiments/MLPOUTERCHECKPOINT6V1/root_actual_component_closed_v1.json'
LEAF = Path(leaf.__file__).resolve()


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def link(path):
    return {'path': str(path), 'sha256': p.sha(path)}


def build():
    packet = c.checked(READY, READY_SHA or p.sha(READY))
    c.require(packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0,
        'Exact CPU-only component preparation required')
    worker_packet = c.checked(Path(packet['worker_preparation']['path']), packet['worker_preparation']['sha256'])
    sources = {str((Path(name) if Path(name).is_absolute() else R / name).relative_to(R)): digest
        for name, digest in packet['source_sha256'].items()}
    peer_link = None
    if PEER is not None:
        peer = c.checked(PEER, PEER_SHA)
        c.require(peer['kind'] == 'V8_thirtytwo_stream_fixed_six_async_v1_independent_source_review'
            and peer['status'] == 'pass_CPU_source_scope_only' and peer['independent_review'] is True
            and peer['reviewed_packet'] == packet['worker_preparation']
            and peer['source_sha256'] == worker_packet['source_sha256'], 'Exact independent32worker review required')
        sources[str(PEER.relative_to(R))] = PEER_SHA
        peer_link = link(PEER)
    for name, digest in sources.items():
        c.require(p.sha(R / name) == digest, 'Prepared component source changed: ' + name)
    for path in (Path(__file__).resolve(), READY, Path(c.__file__), Path(closure.__file__),
            Path(p.__file__), Path(lease.__file__)):
        sources[str(path.relative_to(R))] = p.sha(path)
    entry = ['/usr/bin/python3', str(LEAF), '--execute', '--output', str(O),
        '--owner', str(O / 'parent_owned_v1.json'), '--manifest', str(O / 'manifest.json'),
        '--port', str(leaf.PORT)]
    command = ['env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
        'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'CUBLAS_WORKSPACE_CONFIG=:4096:8',
        'PYTORCH_CUDA_ALLOC_CONF=' + leaf.ALLOC_CONF, 'PYTORCH_ALLOC_CONF=' + leaf.ALLOC_CONF,
        'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2', 'PYTHONDONTWRITEBYTECODE=1',
        'PYTHONPATH=' + str(R / 'benchmarks/.venv/lib/python3.12/site-packages'), *entry]
    manifest = {'kind': 'ROOT_V8_thirtytwo_stream_fixed_six_async_manifest_v1',
        'id': leaf.IDENT, 'unit': leaf.UNIT, 'command': command, 'source_sha256': sources,
        'CPU_preparation': link(READY), 'component_contract': leaf.CONTRACT,
        'worker_preparation': packet['worker_preparation'], 'worker_independent_review': peer_link,
        'resource_request': {**leaf.RESOURCE, 'artifact_root': str(O), 'gpu_uuids': list(leaf.UUIDS)},
        'optimizer_steps': 0, 'model_payload_reads': 0, 'GPU6_touched': False,
        'whole_model_or_fast32k_qualification': False}
    return manifest, entry


def execute(manifest, entry):
    prior = c.checked(PRECEDING, PRECEDING_SHA)
    c.require(prior['status'] == 'pass' and prior['lease']['ended'] is True,
        'Exact preceding MLP natural closure and ended lease required')
    for key in ('terminal', 'manifest', 'owner', 'results'):
        c.checked(Path(prior[key]['path']), prior[key]['sha256'])
    resources = c.live_preflight(manifest, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', manifest)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'resources': resources,
        'all_selected_GPUs_released_before_launch': True, 'preceding_closed_MLP': link(PRECEDING), 'start': stamp()})
    owner = c.launch_owned(manifest, O, lambda owned: None, allowed=[entry])
    print(json.dumps({'event': 'six_GPU_component_owned', 'owner': owner}), flush=True)
    ops = p.Ops()
    while ops.show(owner['unit'])['ActiveState'] in ('active', 'activating', 'deactivating'):
        time.sleep(2)
    terminal = p.terminal_owned(ops, owner)
    outcome = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    fields = dict(line.split('=', 1) for line in outcome.stdout.splitlines() if '=' in line)
    c.require(outcome.returncode == 0, 'Cannot read component terminal result')
    apps = ops.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], timeout=8)
    c.require(apps.returncode == 0 and all(line.split(',')[0].strip() not in leaf.UUIDS
        for line in apps.stdout.splitlines() if line.strip()), 'Component GPU contexts must be gone')
    p.create(O / 'root_actual_natural_terminal_v1.json', {'owner': owner, 'terminal': terminal,
        'outcome': fields, 'selected_GPU_contexts_gone': True, **stamp()})
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, retired = closure.retire_exact_lease(c.load(lease.STATE), O, owner,
            link(O / 'root_actual_natural_terminal_v1.json'), stamp()['UTC'])
        lease.atomic_json(lease.STATE, state)
    passed = terminal['state'] == 'inactive' and fields == {'Result': 'success', 'ExecMainStatus': '0'}
    if not passed:
        p.create(O / 'root_actual_failed_component_lease_closed_v1.json', {'status': 'failed',
            'owner': link(O / 'parent_owned_v1.json'), 'manifest': link(O / 'manifest.json'),
            'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
            'GPU6_touched': False, 'retry_admitted': False, **stamp()})
        raise RuntimeError('Component failed; exact lease closed. Inspect preserved unit.log before any successor.')
    result = c.load(O / 'result.json')
    rows = [c.load(O / f'rank-{rank}.json') for rank in range(6)]
    c.require(result['kind'] == 'V8_thirtytwo_stream_fixed_six_async_component_result_v1'
        and result['strict_component_pass'] is True
        and result['manifest_sha256'] == p.sha(O / 'manifest.json')
        and result['main_pid'] == owner['main_pid'] and result['main_start_ticks'] == owner['main_start_ticks']
        and result['invocation_id'] == owner['invocation_id'], 'Exact owned completed result required')
    for rank, row in enumerate(rows):
        c.require(row['physical_index'] == row['rank'] == rank and row['GPU_uuid'] == leaf.UUIDS[rank]
            and row['strict_component_pass'] is True and row['source_sha256'] == manifest['source_sha256']
            and row['allocator_backend'] == 'cudaMallocAsync'
            and row['allocator_import_environment'] == {'PYTORCH_CUDA_ALLOC_CONF': leaf.ALLOC_CONF,
                'PYTORCH_ALLOC_CONF': leaf.ALLOC_CONF}
            and row['manifest_sha256'] == p.sha(O / 'manifest.json')
            and row['invocation_id'] == owner['invocation_id']
            and ops.start_ticks(row['worker_pid']) != row['worker_start_ticks'], 'Exact completed rank epoch required')
        validate_component_rank(row)
    p.create(O / 'root_actual_component_closed_v1.json', {'status': 'pass',
        'owner': link(O / 'parent_owned_v1.json'), 'manifest': link(O / 'manifest.json'),
        'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
        'results': link(O / 'result.json'), 'ranks': [link(O / f'rank-{rank}.json') for rank in range(6)],
        'GPU6_touched': False, 'whole_model_or_fast32k_qualification': False, **stamp()})
    print(json.dumps({'event': 'six_GPU_component_closed', 'receipt': link(O / 'root_actual_component_closed_v1.json')}), flush=True)


def validate_component_rank(row):
    c.require(row['optimizer_steps'] == 0 and row['full_model_loaded'] is False
        and set(row['cases']) == set(leaf.CASES), 'Exact two-case no-model/no-Step scope required')
    for case in row['cases'].values():
        c.require(case['strict_component_pass'] is True and set(case['runs']) == set(leaf.ORDER)
            and all(max(run['timing']['peak_allocated_bytes'], run['timing']['peak_reserved_bytes']) <= 12 * 2**30
                for run in case['runs'].values()), 'Actual all8/32/8 phase12GiB cap and pass required')
        c.require(set(case['checks']) == {'thirtytwo', 'eight_after'} and all(
            set(checks) == {'forward', 'dQ', 'dK', 'dV'} and all(check['raw_bytes_exact'] is True
                and check['exact_equal'] is True for check in checks.values()) for checks in case['checks'].values())
            and set(case['cross_saved_eight_exact']) == set(leaf.ORDER)
            and all(value is True for value in case['cross_saved_eight_exact'].values()),
            'All full raw FW/dQ/dK/dV and saved-eight hashes required')
        c.require(set(case['profiles']) == {'32'} and case['profiles']['32']['strict_bytes_pass'] is True,
            'Exactly one untimed strict C32 profile per case required')
    c.require(set(row['closed_stream_scopes']) == {'eight', 'thirtytwo'} and all(
        state['scope']['inner_calls'] == state['scope']['drained_calls'] == 304
        and state['scope']['closed'] is True and state['scope']['state_cleared'] is True
        and state['scope']['all_streams_fenced'] is True for state in row['closed_stream_scopes'].values()),
        'Both304-call scope ledgers must be closed, drained, and fenced')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preparation-sha')
    parser.add_argument('--worker-review', type=Path)
    parser.add_argument('--worker-review-sha')
    parser.add_argument('--preceding-closure-sha')
    args = parser.parse_args()
    global READY_SHA, PEER, PEER_SHA, PRECEDING_SHA
    READY_SHA, PEER, PEER_SHA = args.preparation_sha, args.worker_review, args.worker_review_sha
    PRECEDING_SHA = args.preceding_closure_sha
    c.require(not args.execute or all(x is not None for x in (READY_SHA, PEER, PEER_SHA, PRECEDING_SHA)),
        'Exact preparation/review/preceding-natural-closure SHAs required before execution')
    manifest, entry = build()
    if args.execute:
        execute(manifest, entry)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))


if __name__ == '__main__':
    main()
