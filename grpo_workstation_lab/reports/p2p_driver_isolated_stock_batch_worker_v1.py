"""ROOT-owned stock microbatch; stdlib supervisor, no CUDA in this process."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2p_driver_isolated_stock_batch_parent_v1 as parent

READY = parent.LAB / 'reports/p2p_driver_isolated_offline_samples_and_NCCL_control_ROOT_readiness_v1.json'
READY_SHA = '172f9909e4f582934909331abe5701d76e1d642ab20a660a459ed642be656fdd'


def commands():
    parent.controls.require(parent.p.sha(READY) == READY_SHA, 'Exact unchanged offline readiness packet required')
    ready = parent.controls.load(READY)
    cases = []
    for index in range(3):
        pair = ready['future_pair_commands'][index]
        mask = pair['environment']['CUDA_VISIBLE_DEVICES']
        parent.controls.require(set(mask.split(',')) <= set(parent.UUIDS)
            and len(mask.split(',')) == 2, 'Only exact owned pair masks allowed')
        for label in ('bandwidth', 'correctness'):
            cases.append({'name': 'pair' + str(index) + '_' + label, 'kind': label,
                          'physical_indices': pair['physical_indices'],
                          'argv': pair[label + '_argv'], 'environment': pair['environment'],
                          'remove_from_child_environment': [], 'timeout_seconds': 12})
        if index == 0:
            for control in ready['future_NCCL_controls']:
                case = copy.deepcopy(control)
                case['argv'] = [arg.replace('ROOT_ALLOCATED_FREE_PORT', '29821') for arg in case['argv']]
                parent.controls.require(case['environment']['CUDA_VISIBLE_DEVICES'] == ','.join(parent.UUIDS),
                    'Exact original six-rank child UUID mask required')
                cases.append({**case, 'name': 'NCCL_' + case['control'], 'kind': 'NCCL', 'timeout_seconds': 35})
    return cases


def classify(case, returncode, stdout):
    if case['kind'] == 'correctness' and returncode == 2:
        return 'unsupported_or_waived'
    if returncode != 0:
        return 'command_failed'
    if case['kind'] == 'correctness':
        return 'P2P_correctness_pass' if 'Test passed' in stdout else 'missing_correctness_receipt'
    if case['kind'] == 'bandwidth':
        return ('bandwidth_recorded_peer_unsupported' if 'CANNOT Access Peer' in stdout
                else 'bandwidth_recorded_capability_matrix_requires_inspection')
    rows = []
    for line in stdout.splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get('kind') == 'p2p_driver_isolated_NCCL_control_worker_v1':
            rows.append(row)
    good = (len(rows) == 1 and rows[0].get('status') == 'synthetic_control_pass'
            and rows[0].get('p2p_control') == case['control']
            and rows[0].get('CUDA_VISIBLE_DEVICES') == case['environment']['CUDA_VISIBLE_DEVICES'])
    return 'synthetic_NCCL_control_pass' if good else 'missing_NCCL_control_receipt'


def run(manifest_path):
    begin = time.monotonic()
    manifest = parent.controls.load(manifest_path)
    parent.validate_manifest(manifest)
    parent.controls.verify_pins(manifest['source_sha256'])
    gate = parent.cycle_gate(manifest['cycle_admission']['summary']['sha256'])
    parent.controls.require(gate == manifest['cycle_admission'], 'Exact saved sixth-cycle admission changed')
    parent.stock_gate()
    deadline = begin + 110  # Ten seconds remain inside the original120s cgroup deadline.
    owner_path = parent.OUT / 'parent_owned_v1.json'
    while not owner_path.exists() and time.monotonic() - begin < 8:
        time.sleep(.05)
    owner = parent.controls.load(owner_path)
    pid = os.getpid(); start = parent.p.Ops().start_ticks(pid)
    parent.controls.require(owner['main_pid'] == pid and owner['main_start_ticks'] == start
        and owner['invocation_id'] == os.environ.get('INVOCATION_ID'), 'Actual original batch owner epoch required')
    admission = parent.controls.load(parent.OUT / 'parent_admission_v1.json')
    parent.controls.require(admission['root_authorized_once'] is True
        and admission['manifest_sha256'] == parent.p.sha(manifest_path), 'Actual ROOT admission required')
    bound = {'kind': 'p2p_driver_isolated_stock_batch_v1', 'worker_pid': pid, 'worker_start_ticks': start,
             'invocation_id': owner['invocation_id'], 'manifest_sha256': parent.p.sha(manifest_path),
             'source_sha256': manifest['source_sha256'], 'optimizer_steps': 0, 'driver_changes': 0}
    parent.p.create(parent.OUT / 'batch_started.json', {**bound, 'UTC': datetime.now(timezone.utc).isoformat()})
    results = []; stop = None; paired_budget = None
    for case in commands():
        remaining = deadline - time.monotonic()
        if case['name'] == 'NCCL_default':
            paired_budget = remaining >= 72
        if stop or remaining < case['timeout_seconds'] + 1 or (case['kind'] == 'NCCL' and not paired_budget):
            results.append({'name': case['name'], 'status': 'not_launched',
                            'reason': stop or 'remaining_batch_deadline_insufficient'})
            continue
        stdout_path = parent.OUT / (case['name'] + '.stdout')
        stderr_path = parent.OUT / (case['name'] + '.stderr')
        env = os.environ.copy()
        for key in case['remove_from_child_environment']:
            env.pop(key, None)
        env.update(case['environment'])
        parent.p.create(parent.OUT / (case['name'] + '_started.json'),
                        {**case, 'parent_invocation_id': owner['invocation_id'],
                         'actual_start_UTC': datetime.now(timezone.utc).isoformat()})
        started = time.monotonic(); exitcode = None
        with stdout_path.open('xb') as out, stderr_path.open('xb') as err:
            try:
                completed = subprocess.run(case['argv'], env=env, stdout=out, stderr=err,
                                           timeout=case['timeout_seconds'], check=False)
                exitcode = completed.returncode
            except subprocess.TimeoutExpired:
                stop = 'owned_child_timeout_no_retry'
        stdout = stdout_path.read_text(errors='replace')
        outcome = 'timeout' if exitcode is None else classify(case, exitcode, stdout)
        row = {'name': case['name'], 'status': outcome, 'argv': case['argv'],
               'environment_overrides': case['environment'],
               'removed_environment_keys': case['remove_from_child_environment'],
               'actual_exitcode': exitcode, 'elapsed_seconds': time.monotonic() - started,
               'stdout': {'path': str(stdout_path), 'sha256': parent.p.sha(stdout_path)},
               'stderr': {'path': str(stderr_path), 'sha256': parent.p.sha(stderr_path)}}
        parent.p.create(parent.OUT / (case['name'] + '_result.json'), row); results.append(row)
        if outcome in ('command_failed', 'missing_correctness_receipt', 'missing_NCCL_control_receipt'):
            stop = 'owned_child_failure_no_retry'
    report = {**bound, 'status': 'stock_empirical_batch_failed' if stop else 'stock_empirical_batch_recorded',
              'cases': results, 'elapsed_seconds': time.monotonic() - begin, 'stop_reason': stop,
              'NCCL_control_pair_complete': all(any(r['name'] == 'NCCL_' + label
                  and r['status'] == 'synthetic_NCCL_control_pass' for r in results) for label in ('default', 'disabled')),
              'patched_driver_loaded_or_measured': False, 'project_speedup_measured': False,
              'whole_model_or_policy_qualified': False, 'unsupported_or_waived_is_pass': False,
              'retry_count': 0, 'source_ready': {'path': str(READY), 'sha256': READY_SHA}}
    parent.p.create(parent.OUT / 'batch_result.json', report)
    print(json.dumps({'status': report['status'], 'cases': [{k: r[k] for k in ('name', 'status')} for r in results]}), flush=True)
    if stop:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--manifest', type=Path)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': parent.IDENT, 'cases': commands(), 'CUDA_imports': 0}))
        return
    parent.controls.require(args.manifest and args.manifest.resolve() == parent.OUT / 'manifest.json',
        'Exact ROOT-created stock manifest required')
    run(args.manifest.resolve())


if __name__ == '__main__': main()
