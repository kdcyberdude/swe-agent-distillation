"""One authorized manual forensic run with retained resource/terminal receipts."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AP = HERE / 'grpo31-v5-one-request-contract-audit-resume-20261009-admitted-plan-v1.json'
AP_SHA = '7da6f1a74782ffcda37ebcf117f60327bd8ac4d8ca77ac6c0749bc7a04d01e96'
HELD = HERE / 'grpo31-v5-one-request-contract-audit-resume-20261009-preparation-v1.json'
WORKER = HERE / 'grpo31_v5_one_request_contract_audit_resume_20261009_v1.py'
OUT = HERE / 'grpo31-v5-one-request-contract-audit-resume-20261009-actual-v1'
LIMIT = 2**30


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write('\n')


def tree_rss(pid):
    pending, seen, total = [pid], set(), 0
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            total += int(Path(f'/proc/{current}/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
            pending.extend(int(x) for x in Path(f'/proc/{current}/task/{current}/children').read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            pass
    return total, sorted(seen)


def main():
    assert os.sched_getaffinity(0) == {21} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert resource.getrlimit(resource.RLIMIT_AS)[0] <= LIMIT
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    assert sha(AP) == AP_SHA and not OUT.exists()
    plan, held = json.loads(AP.read_text()), json.loads(HELD.read_text())
    assert plan['root_authorized_once'] is True
    assert plan['held_preparation'] == {'path': str(HELD), 'sha256': sha(HELD)}
    assert plan['source_sha256'] == held['source_sha256'] and sha(WORKER) == plan['source_sha256'][str(WORKER)]
    command = ['/usr/bin/python3', str(WORKER), '--run', '--plan', str(AP), '--output', str(OUT / 'result.json')]
    expected = [str(OUT / 'result.json') if x == '{output}/result.json' else x for x in held['command']]
    assert command == expected
    OUT.mkdir(mode=0o700)
    write(OUT / 'root-admission.json', {'schema': 'grpo31_manual_forensic_root_admission_v1',
        'created_utc': stamp(), 'authority': 'Root explicitly authorized exactly one manual retained forensic run; no queue or GPU dispatch.',
        'admitted_plan': {'path': str(AP), 'sha256': AP_SHA}, 'held_preparation': plan['held_preparation'],
        'controller': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)},
        'worker': {'path': str(WORKER), 'sha256': sha(WORKER)}, 'command': command,
        'allocation': {'CPU_affinity': [21], 'math_threads': 1, 'max_combined_process_tree_RSS_bytes': LIMIT,
            'max_address_space_bytes': LIMIT, 'controller_seconds': 90, 'worker_alarm_seconds': 85,
            'GPU_jobs': 0, 'CUDA_VISIBLE_DEVICES': ''},
        'shared_budget': {'root_TRAIN29_GPU0_collect_allocation_CPU': 5, 'root_TRAIN29_RAM_GiB': 64,
            'forensic_CPU': 1, 'forensic_RAM_GiB': 1, 'combined_CPU': 6, 'combined_RAM_GiB': 65,
            'host_CPU_budget': 26, 'host_RAM_budget_GiB': 209, 'CPU21_disjoint_from_root_collect_allocation': True}})
    started, start_utc = time.monotonic(), stamp()
    peak, samples, reason, pids = 0, 0, 'completed', []
    with (OUT / 'worker.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while process.poll() is None:
            usage, pids = tree_rss(os.getpid())
            samples += 1
            peak = max(peak, usage)
            if usage > LIMIT or time.monotonic() - started >= 90:
                reason = 'combined_process_tree_RSS_limit' if usage > LIMIT else 'controller_timeout'
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(0.02)
        exit_code = process.wait()
    receipt = {'schema': 'grpo31_manual_forensic_actual_resource_receipt_v1', 'started_utc': start_utc,
        'finished_utc': stamp(), 'exit_code': exit_code, 'reason': reason, 'wall_seconds': time.monotonic() - started,
        'worker_pid': process.pid, 'worker_terminal_observed': True, 'new_session_process_group': process.pid,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
        'max_combined_process_tree_RSS_bytes': peak, 'RSS_samples': samples, 'last_observed_tree_PIDs': pids,
        'result_retained': (OUT / 'result.json').is_file(), 'log': str(OUT / 'worker.log'),
        'queue_mutated': False, 'GPU_jobs_dispatched': 0, 'admitted_plan_sha256': AP_SHA}
    if receipt['result_retained']:
        receipt['result_sha256'] = sha(OUT / 'result.json')
    else:
        write(OUT / 'result.json', {'schema': 'grpo31_manual_forensic_first_failure_v1',
            'status': 'NO_WORKER_RESULT_RETAINED_CONTROLLER_FAILURE', 'exit_code': exit_code, 'reason': reason,
            'qualification': {'complete_cycle': False, 'performance': False, 'numerical': None}})
        receipt['controller_failure_result_sha256'] = sha(OUT / 'result.json')
    write(OUT / 'receipt.json', receipt)
    print(json.dumps(receipt, sort_keys=True))
    raise SystemExit(exit_code)


if __name__ == '__main__':
    main()
