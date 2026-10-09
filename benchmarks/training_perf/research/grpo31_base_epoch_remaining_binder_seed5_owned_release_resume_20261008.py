"""Root-authorized exact seed5 SUMMARY ownership recovery and original cleanup."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

import grpo31_base_epoch_next_supervisor_v4_resume_20261008 as supervisor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PID = 598842
START = 5316587
BOOT = '9a03dbbf-668b-48a4-aabd-472479101c80'
SUMMARY_INVOCATION = 'db7e5009111d4e5e9a263578d0555e34'
SUMMARY_PID = 598875
SUMMARY_START = 5316819
SUMMARY_MANIFEST_SHA = '395ca3b29f3221be3c7fdd8f5e2f4eee7541c654e2cedca74b63b0e068a3e044'
WORKER = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_BASE_epoch_seed5_resume_20261008_v5/worker'
SUMMARY = ROOT / 'grpo_workstation_lab/experiments/RESUMFROZENOCT08SEED5A'
PLAN = HERE / 'grpo31-base-epoch-group-seed5-resume-20261008-admitted-plan-v5.json'


def require(value, message):
    if not value: raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def controller():
    process = Path('/proc') / str(PID)
    ticks = int((process / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    command = (process / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    require(ticks == START and command == ['/usr/bin/python3', str(Path(supervisor.__file__).resolve()),
        '--run', '--plan', str(PLAN), '--output', str(WORKER)], 'Exact live root queue worker epoch/argv required')
    inventory = json.loads((ROOT / 'grpo_workstation_lab/inventory/hardware.json').read_text())['gpus']
    wanted = {str(ROOT / 'grpo_workstation_lab/orchestration/lease.lock'): 'READ',
        **{str(ROOT / 'grpo_workstation_lab/orchestration/gpu-leases' / (inventory[index]['uuid'] + '.lock')): 'WRITE' for index in (2, 3, 4, 5)}}
    locks = {}
    for descriptor in (process / 'fd').iterdir():
        target = os.readlink(descriptor)
        if target in wanted:
            info = (process / 'fdinfo' / descriptor.name).read_text()
            require('FLOCK' in info and wanted[target] in info, 'Actual inherited root lease lock mode required')
            locks[target] = {'descriptor': int(descriptor.name), 'fdinfo': info}
    require(set(locks) == set(wanted), 'All actual root GPU2–5 and shared lab lease descriptors required')
    require(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == BOOT, 'Current actual boot changed')
    return {'pid': PID, 'start_ticks': ticks, 'argv': command, 'locks': locks, 'boot_id': BOOT}


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--release', action='store_true'); args = parser.parse_args()
    if not args.release:
        print('{"status":"DEFAULT_OFF","signals":0,"GPU_calls":0}'); return
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded ownership recovery110s'))); signal.alarm(110)
    output = HERE / 'grpo31-base-remaining-seed5-owned-release-resume-20261008-result-v1.json'
    require(not output.exists(), 'Append-only actual ownership recovery result required')
    root_owner = controller(); runtime = supervisor.prepared(5); p, _ = runtime['support'](); ops = p.Ops()
    require(sha(SUMMARY / 'manifest.json') == SUMMARY_MANIFEST_SHA, 'Exact actual SUMMARY manifest changed')
    manifest = json.loads((SUMMARY / 'manifest.json').read_text()); returned = json.loads((SUMMARY / 'parent_launch_return.json').read_text())
    require(manifest['unit'] == 'grpo-lab-resumfrozenoct08seed5a.service'
        and manifest['resource_request']['physical_gpu_indices'] == [2, 3, 4]
        and manifest['resource_request']['timeout_seconds'] == 3300 and manifest['resource_request']['timeout_stop_seconds'] == 30,
        'Only original bounded owned SUMMARY service')
    job = json.loads((WORKER.parent / 'job.json').read_text())
    require(job['gpus'] == [2, 3, 4, 5] and job['timeout_seconds'] == 3600 and job['root_authorized_once'] is True,
        'Actual admitted root seed5 queue resource contract')
    for path, digest in job['source_sha256'].items(): require(sha(path) == digest, 'Actual root-admitted source changed: ' + path)
    require(p._returned_invocation(manifest['unit'], returned['stderr']) == SUMMARY_INVOCATION, 'Exact genuine returned launch invocation')
    allowed = [manifest['command'][2:], manifest['actor_argv'], [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['actor_argv']]]
    owner = p.identity(ops, manifest['unit'], allowed, invocation=SUMMARY_INVOCATION); owner['allowed_cmdlines'] = allowed
    require(owner['main_pid'] == SUMMARY_PID and owner['main_start_ticks'] == SUMMARY_START,
        'Actual verified SUMMARY PID/start epoch changed')
    residents = []
    for file in sorted((SUMMARY / 'resident').glob('resident-pp*-*.json')):
        row = json.loads(file.read_text()); process = Path('/proc') / str(row['pid'])
        require(row['invocation_id'] == SUMMARY_INVOCATION and owner['control_group'] in (process / 'cgroup').read_text()
            and row['pp_layers'] == [20 * row['pp_rank'], 20 * (row['pp_rank'] + 1)], 'Actual original PP3 worker owner/range changed')
        residents.append({'path': str(file), 'sha256': sha(file), 'pp_rank': row['pp_rank'], 'pid': row['pid'],
            'start_ticks': ops.start_ticks(row['pid'])})
    require([row['pp_rank'] for row in residents] == [0, 1, 2], 'All actual original SUMMARY PP ranks required')
    tmp = json.loads((SUMMARY / 'private_TMP_identity.json').read_text()); stat = Path(tmp['path']).lstat()
    require(tmp['path'] == manifest['private_TMP'] and tmp['unit'] == owner['unit'] and tmp['invocation_id'] == owner['invocation_id']
        and tmp['device'] == stat.st_dev and tmp['inode'] == stat.st_ino and tmp['uid'] == stat.st_uid == os.getuid(),
        'Actual private TMP owner/device/inode before original cleanup')
    original_began = START / os.sysconf('SC_CLK_TCK')
    deadline = min(original_began + runtime['GLOBAL_DEADLINE'], time.monotonic() + 45)
    require(deadline > time.monotonic(), 'Original controller/cleanup envelope has elapsed')
    result = {'schema': 'grpo31_seed5_root_authorized_actual_summary_ownership_recovery_v1', 'root_authorization':
        'Root authorized exact original cleanup_service after verified owner recovery; no forced or foreign signal.',
        'controller': root_owner, 'actual_recovered_owner': owner, 'manifest_sha256': SUMMARY_MANIFEST_SHA,
        'actual_PP_residents': residents, 'private_TMP_before': tmp, 'deadline_monotonic': deadline,
        'created_parent_owned_service_receipt': False, 'GPU_HTTP_framework_calls': 0,
        'source': {'path': str(Path(__file__).resolve()), 'sha256': sha(__file__)}}
    try:
        controller()
        now = p.identity(ops, owner['unit'], allowed, invocation=owner['invocation_id'])
        require(all(now[key] == owner[key] for key in ('main_pid', 'main_start_ticks', 'control_group', 'cmdline')),
            'Immediate before-action SUMMARY identity changed')
        result['original_cleanup_result'] = runtime['cleanup_service'](p, owner, manifest, deadline)
        result['status'] = 'EXACT_OWNED_SUMMARY_CLOSED'; result['terminal'] = p.terminal_owned(ops, owner)
    except BaseException as error:
        result.update(status='OWNED_CLEANUP_FAILED_RETAIN_LEASES', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        result['resources'] = {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
        if (WORKER / 'result.json').exists(): result['original_phase_result'] = json.loads((WORKER / 'result.json').read_text())
        with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'path': str(output), 'sha256': sha(output), 'status': result['status'], 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
