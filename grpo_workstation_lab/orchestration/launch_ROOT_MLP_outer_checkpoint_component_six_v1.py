"""ROOT-owned six-card source-bound MLP outer-checkpoint B/C/B; default CPU dry."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import time

import launch_context32k13_parent_v1 as c
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as closure

R, G, p, lease = c.R, c.G, c.p, c.lease
O = G / 'experiments/MLPOUTERCHECKPOINT6V1'
LEAF = G / 'adapters/actual_MLP_outer_checkpoint_component_six_v1.py'
READY = G / 'reports/ROOT_MLP_outer_checkpoint_component_six_v1_CPU_preparation.json'
READY_SHA = None
WORKER_REVIEW, WORKER_REVIEW_SHA = None, None
COMPLETE = G / 'experiments/HARDWAREATTENTIONCAL6V1/root_actual_calibration_closed_v1.json'
COMPLETE_SHA = '7ace7381f51b551d7ebb8d660822f3adf81b43c4d4a79febbd28f4a08c63f52a'
GPU_QUERY = 'index,uuid,clocks.current.sm,clocks.current.memory,clocks.max.sm,utilization.gpu,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current'


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def link(path):
    return {'path': str(path), 'sha256': p.sha(path)}


def build():
    packet = c.checked(READY, READY_SHA or p.sha(READY))
    c.require(packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0,
        'Exact CPU-only leaf preparation required')
    for name, digest in packet['source_sha256'].items():
        c.require(p.sha(Path(name)) == digest, 'Prepared probe source changed')
    worker_packet = c.checked(Path(packet['worker_preparation']['path']), packet['worker_preparation']['sha256'])
    c.require(worker_packet['CPU_checks_status'] == 'pass' and worker_packet['GPU_runtime_actions'] == 0,
        'Exact worker CPU preparation required')
    gpu_uuids = [row['uuid'] for row in c.load(G / 'inventory/hardware.json')['gpus'][:6]]
    entry = ['/usr/bin/python3', str(LEAF), '--execute', '--output', str(O / 'measurements')]
    command = ['env', 'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
        'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'OMP_NUM_THREADS=2', 'MKL_NUM_THREADS=2',
        'PYTHONDONTWRITEBYTECODE=1', 'PYTHONPATH=' + str(R / 'benchmarks/.venv/lib/python3.12/site-packages'), *entry]
    sources = {str(Path(name).relative_to(R)): digest for name, digest in packet['source_sha256'].items()}
    for path in (Path(__file__), READY, Path(c.__file__), Path(closure.__file__), Path(p.__file__), Path(lease.__file__)):
        sources[str(path.relative_to(R))] = p.sha(path)
    review_link = None
    if WORKER_REVIEW is not None:
        review = c.checked(WORKER_REVIEW, WORKER_REVIEW_SHA)
        c.require(review['kind'] == 'actual_MLP_outer_checkpoint_component_six_v1_independent_source_review'
            and review['status'] == 'pass_CPU_source_scope_only' and review['independent_review'] is True
            and review['reviewed_packet'] == packet['worker_preparation']
            and review['source_sha256'] == worker_packet['source_sha256'], 'Exact independent worker source review required')
        review_link = link(WORKER_REVIEW)
        sources[str(WORKER_REVIEW.relative_to(R))] = WORKER_REVIEW_SHA
    manifest = {'kind': 'ROOT_actual_MLP_outer_checkpoint_component_six_v1',
        'id': O.name, 'unit': 'grpo-lab-mlpoutercheckpoint6v1.service', 'command': command,
        'source_sha256': sources, 'CPU_preparation': link(READY),
        'worker_preparation': packet['worker_preparation'], 'component_contract': packet['component_contract'],
        'worker_independent_review': review_link,
        'author_model_payload_reads': 0, 'runtime_payload_scope': 'Only exact source-bound frozen layer5 MLP component operands', 'optimizer_steps': 0, 'GPU6_touched': False,
        'absolute_ceiling_or_training_qualification': False,
        'resource_request': {**packet['resource_request'], 'artifact_root': str(O), 'gpu_uuids': gpu_uuids}}
    return manifest, entry


def validate_component_results(result, rows):
    c.require(result['kind'] == 'actual_MLP_outer_checkpoint_component_six_complete_v1'
        and result['strict_component_pass'] is True and result['source_bound'] is True
        and result['optimizer_steps'] == 0, 'Exact source-bound B/C/B complete result required')
    c.require(len(rows) == 6 and [row['physical_index'] for row in rows] == list(range(6)),
        'All six distinct physical cards required')
    for row in rows:
        c.require(row['strict_component_pass'] is True and row['source_bound'] is True
            and row['optimizer_steps'] == 0 and 0 <= row['torch_peak_reserved_device_bytes'] <= 8 * 2**30,
            'Each rank requires exact B/C/B raw pass, no Step, and actual8GiB reserved cap')
        c.require(set(row['checks']) == {'candidate', 'baseline_after'}
            and all(set(checks) == {'forward', 'input_gradient'} and all(
                check['raw_bytes_exact'] is True and check['exact_equal'] is True for check in checks.values())
                for checks in row['checks'].values()), 'All full forward/inputVJP raw B/C/B bytes required')


def execute(manifest, entry):
    completed = c.checked(COMPLETE, COMPLETE_SHA)
    c.require(completed['status'] == 'pass' and completed['lease']['ended'] is True,
        'Successful preceding calibration and exact ended lease required')
    for name in ('terminal', 'owner', 'manifest', 'results'):
        c.checked(Path(completed[name]['path']), completed[name]['sha256'])
    resources = c.live_preflight(manifest, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', manifest)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(O / 'manifest.json'), 'all_selected_GPUs_released_before_launch': True,
        'manifest': link(O / 'manifest.json'), 'preceding_closed_component': link(COMPLETE),
        'resources': resources, 'start': stamp()})
    owner = c.launch_owned(manifest, O, lambda owner: None, allowed=[entry])
    print(json.dumps({'event': 'MLP_outer_checkpoint_owned_six_GPU_launch', 'owner': owner}), flush=True)
    ops = p.Ops()
    with (O / 'passive_clock_samples_v1.jsonl').open('x') as handle:
        while ops.show(owner['unit'])['ActiveState'] in ('active', 'activating', 'deactivating'):
            before = stamp()
            sample = subprocess.run(['nvidia-smi', '-i', '0,1,2,3,4,5', '--query-gpu=' + GPU_QUERY,
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=8)
            c.require(sample.returncode == 0, 'Passive selected-card clock query failed')
            handle.write(json.dumps({'before': before, 'after': stamp(), 'query': GPU_QUERY,
                'csv': sample.stdout}) + '\n')
            handle.flush()
            time.sleep(.1)
    terminal = p.terminal_owned(ops, owner)
    outcome = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    fields = dict(line.split('=', 1) for line in outcome.stdout.splitlines() if '=' in line)
    c.require(terminal['state'] == 'inactive' and outcome.returncode == 0
        and fields == {'Result': 'success', 'ExecMainStatus': '0'}, 'Natural successful calibration required')
    result = c.load(O / 'measurements/result.json')
    rows = [c.load(O / 'measurements' / f'rank{rank}.json') for rank in range(6)]
    validate_component_results(result, rows)
    c.require(result['manifest_sha256'] == p.sha(O / 'manifest.json')
        and result['invocation_id'] == owner['invocation_id']
        and all(row['manifest_sha256'] == result['manifest_sha256']
            and row['invocation_id'] == owner['invocation_id'] and row['source_sha256'] == manifest['source_sha256']
            and row['contract'] == manifest['component_contract'] for row in rows)
        and len({(row['worker_pid'], row['worker_start_ticks']) for row in rows}) == 6,
        'Exact source/contract/manifest and six distinct owned worker epochs required')
    apps = ops.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], timeout=8)
    c.require(apps.returncode == 0 and all(line.split(',')[0].strip() not in manifest['resource_request']['gpu_uuids']
        for line in apps.stdout.splitlines() if line.strip()), 'Calibration GPU contexts must be gone')
    p.create(O / 'root_actual_natural_terminal_v1.json', {'owner': owner, 'terminal': terminal, 'outcome': fields, **stamp()})
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, retired = closure.retire_exact_lease(c.load(lease.STATE), O, owner,
            link(O / 'root_actual_natural_terminal_v1.json'), stamp()['UTC'])
        lease.atomic_json(lease.STATE, state)
    p.create(O / 'root_actual_component_closed_v1.json', {'status': 'pass',
        'owner': link(O / 'parent_owned_v1.json'), 'manifest': link(O / 'manifest.json'),
        'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
        'results': link(O / 'measurements/result.json'),
        'ranks': [link(O / 'measurements' / f'rank{rank}.json') for rank in range(6)],
        'clock_samples': link(O / 'passive_clock_samples_v1.jsonl'),
        'GPU6_touched': False, 'absolute_ceiling_or_training_qualification': False, **stamp()})
    print(json.dumps({'event': 'actual_MLP_outer_checkpoint_component_closed', 'receipt': link(O / 'root_actual_component_closed_v1.json')}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--preparation-sha')
    parser.add_argument('--worker-review', type=Path)
    parser.add_argument('--worker-review-sha')
    args = parser.parse_args()
    global READY_SHA, WORKER_REVIEW, WORKER_REVIEW_SHA
    READY_SHA = args.preparation_sha
    WORKER_REVIEW, WORKER_REVIEW_SHA = args.worker_review, args.worker_review_sha
    c.require(not args.execute or READY_SHA is not None, 'Exact preparation SHA required for execution')
    c.require(not args.execute or (WORKER_REVIEW is not None and WORKER_REVIEW_SHA is not None),
        'Exact independent worker review path/SHA required before runtime')
    manifest, entry = build()
    if args.execute:
        execute(manifest, entry)
    else:
        print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'allowed_owner_cmdlines': [entry]}))


if __name__ == '__main__':
    main()
