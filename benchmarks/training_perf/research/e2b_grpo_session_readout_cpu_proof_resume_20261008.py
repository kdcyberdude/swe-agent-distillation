"""Small synthetic admission/role/scope proof; no actual outcome is read."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

import e2b_grpo_session_readout_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
checks = []


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def ok(label, function):
    function()
    checks.append(label)


def rejects(label, function):
    try:
        function()
    except (ValueError, KeyError, FileNotFoundError):
        checks.append(label)
    else:
        raise AssertionError('Expected rejection: ' + label)


def fixture(directory):
    job = directory / 'synthetic-current-cycle'
    sources = job / 'sources'
    sources.mkdir(parents=True)
    packet = {'optimization_protocol': reader.PROTOCOL,
        'identity': {'optimization_protocol': reader.PROTOCOL, 'arithmetic_mode': reader.ARITHMETIC},
        'qualification': {'original_two_chat_correspondence_status': 'FAILED_UNCHANGED', 'training_quality_qualified': False},
        'learner_sequence_max': 8192, 'task_id': 'fastapi_14301', 'seeds': list(range(731731, 731737)),
        'source_sha256': {}, 'cycle_id': 'synthetic-current'}
    root = {'status': 'ADMITTED_BOUNDED_DIAGNOSTIC_CYCLE', 'packet_sha256': '',
        'automatic_promotion': False, 'training_quality_qualified': False}
    def archive(value):
        raw = (json.dumps(value) + '\n').encode()
        digest = hashlib.sha256(raw).hexdigest()
        (sources / digest).write_bytes(raw)
        return digest
    packet_digest = archive(packet)
    root['packet_sha256'] = packet_digest
    root_digest = archive(root)
    entry_digest = archive({'source_only': True})
    command = ['python', '/source/entry.py', '--packet', '/source/packet.json', '--output', '{output}', '--run']
    manifest = {'label': job.name, 'command': command, 'kind': 'diagnostic', 'dispatch_allowed': True,
        'environment': {}, 'diagnostic_timing': True, 'controlled_performance_comparison': False,
        'automatic_promotion': False, 'candidate_state': 'provisional', 'optimization_protocol': reader.PROTOCOL,
        'decision': 'synthetic declared before outcomes', 'gpus': [0, 2], 'cpu_threads': 14, 'worker_threads': 4,
        'max_ram_gib': 64, 'timeout_seconds': 1200, 'max_gpu_memory_mib': {'0': 30000, '2': 22528},
        'root_lifecycle_admission': '/source/root.json', 'root_lifecycle_admission_sha256': root_digest,
        'source_sha256': {'/source/packet.json': packet_digest, '/source/root.json': root_digest, '/source/entry.py': entry_digest}}
    write(job / 'job.json', manifest)
    uuids = ['GPU-synthetic0', 'GPU-synthetic2']
    actual = [arg.replace('{output}', str(job / 'worker')) for arg in command]
    launch = {'command': actual, 'job_sha256': reader.sha(job / 'job.json'), 'source_sha256': manifest['source_sha256'],
        'decision': manifest['decision'], 'gpus': [0, 2], 'uuids': uuids, 'cores': list(range(14)), 'pid': 111,
        'environment': {'CUDA_VISIBLE_DEVICES': ','.join(uuids), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}}
    receipt = {'label': job.name, 'command': actual, 'decision': manifest['decision'], 'gpus': [0, 2],
        'reason': 'completed', 'timed_out': False, 'exit_code': 1, 'wall_seconds': 3.}
    write(job / 'launch.json', launch)
    write(job / 'receipt.json', receipt)
    plan = {'job': str(job), 'expected': {'label': job.name, 'command': command, 'UUIDs': uuids,
        'manifest': {'path': '/source/manifest.json', 'sha256': launch['job_sha256']},
        'packet': {'path': '/source/packet.json', 'sha256': packet_digest},
        'entry': {'path': '/source/entry.py', 'sha256': entry_digest},
        'root_admission': {'path': '/source/root.json', 'sha256': root_digest}},
        'basis_reader': {'path': '/not-executed/existing_reader.py'}, 'failure_lineage': []}
    return job, plan, launch, receipt, packet


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    result = subprocess.run([sys.executable, str(reader.Path(reader.__file__)), '--plan', '/missing', '--job', '/missing'],
        check=True, text=True, capture_output=True, timeout=10, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    require = reader.require
    require(json.loads(result.stdout)['status'] == 'prepared_only', 'Default-off readout accessed nonexistent plan')
    checks.append('defaultoff rejects all outcome dependency via no-run prepared path')
    with tempfile.TemporaryDirectory() as temporary:
        job, plan, launch, receipt, packet = fixture(Path(temporary))
        ok('full synthetic current root archive/launch/resource admission before worker reads', lambda: reader.admission(job, plan))
        for key, value in [('wall_seconds', 1200.1), ('exit_code', 7), ('timed_out', True), ('resource_violation', 'RAM')]:
            bad = {**receipt, key: value}
            write(job / 'receipt.json', bad)
            rejects('queue ' + key + ' fails original gate before outcomes', lambda: reader.admission(job, plan))
        write(job / 'receipt.json', receipt)
        for key, value in [('cores', list(range(1, 15))), ('uuids', ['foreign', launch['uuids'][1]]), ('command', launch['command'][:-1])]:
            write(job / 'launch.json', {**launch, key: value})
            rejects('launch ' + key + ' cannot substitute role/device/argv', lambda: reader.admission(job, plan))
        bad = copy.deepcopy(launch)
        bad['environment']['OMP_NUM_THREADS'] = '8'
        write(job / 'launch.json', bad)
        rejects('thread cap differs before outcomes', lambda: reader.admission(job, plan))
        write(job / 'launch.json', launch)
        missing = reader.assess(job, plan)
        require(missing['status'] == 'NO_PARENT_REPORT_FAILURE_RETAINED'
            and not missing['complete_cycle_mechanics_supported'] and missing['original_saved_onpolicy_status'] == 'FAILED_UNCHANGED'
            and not missing['training_quality_qualified'], 'Missing output promoted')
        checks.append('source-admitted failed prefix with no parent report retains failure/no quality')
        worker = job / 'worker'
        worker.mkdir()
        group = {'pid': 201, 'ticks': 400, 'ppid': 111, 'pgid': 201, 'sid': 201, 'uid': 1000,
            'cores': list(range(8)), 'label': 'actor0'}
        descendant = {'pid': 301, 'ticks': 500, 'ppid': 111, 'pgid': 301, 'sid': 201, 'uid': 1000}
        rows = [{'binding': 'spawned_group', 'wall_time_ns': 1, **group},
            {'binding': 'adopted_anchored_session_descendant', 'wall_time_ns': 2, 'identity': descendant, 'group': group, 'recorded_leader_current': None, 'prior_start_bound_session_anchor': True}]
        def role_rows(value):
            (worker / 'cpu-partition-bindings.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in value))
        role_rows(rows)
        require(reader.roles(worker, launch)['adopted_owned_bindings'] == 1, 'Adopted role receipt lost')
        checks.append('recorded adopted own group start/session/user binds without leader liveness guess')
        for key, value in [('ticks', 1), ('sid', 999), ('uid', 999)]:
            bad = copy.deepcopy(rows)
            bad[1]['identity'][key] = value
            role_rows(bad)
            rejects('adopted ' + key + ' identity violation fails', lambda: reader.roles(worker, launch))
        bad = copy.deepcopy(rows)
        bad[1]['prior_start_bound_session_anchor'] = False
        role_rows(bad)
        rejects('new orphan PGID without recorded session anchor rejects', lambda: reader.roles(worker, launch))
        bad = copy.deepcopy(rows)
        bad[1]['binding'] = 'live_spawned_session_descendant'
        bad[1]['recorded_leader_current'] = {key: group[key] for key in ('pid', 'ticks', 'ppid', 'pgid', 'sid', 'uid')}
        role_rows(bad)
        reader.roles(worker, launch)
        checks.append('live original session leader admits different owned descendant PGID')
        bad[1]['recorded_leader_current']['ticks'] += 1
        role_rows(bad)
        rejects('recycled live session leader start rejects', lambda: reader.roles(worker, launch))
        bad = copy.deepcopy(rows)
        bad[0]['cores'] = [12, 13]
        role_rows(bad)
        rejects('recorded actor affinity partition changed fails', lambda: reader.roles(worker, launch))
        all_roles = ['actor0', *[f'collector{i}' for i in range(6)], 'update', 'actor1', 'restore']
        role_rows([{'binding': 'spawned_group', 'wall_time_ns': i + 1,
            'pid': 200 + i, 'ticks': 400 + i, 'ppid': 111, 'pgid': 200 + i, 'sid': 200 + i, 'uid': 1000,
            'cores': list(range(8)) if label.startswith('actor') else (list(range(8, 12)) if label in ('update', 'restore') else [12, 13]),
            'label': label} for i, label in enumerate(all_roles)])
        parent = {'complete_parent_wall_seconds': 3., 'peak_process_RSS_bytes': 1000, 'Docker_memory_cap_bytes': 8 * 2**30,
            'cycle_id': packet['cycle_id'], 'lifecycle_order': 'original: actor resident during learner update/export; fresh actor reload then fresh Adam/RNG restore',
            'original_onpolicy_correspondence_gate_enforced': False,
            'cycle': {'fresh_attempts': 6, 'new_tool_attempts': 6, 'complete_wall_seconds': 2.}}
        write(worker / 'full-cycle-parent.json', parent)
        # Existing independently tested arithmetic/episode/energy verifier is
        # intentionally stubbed; this proof tests only new completion/scope logic.
        verified = {'status': 'full_cycle_mechanics_supported', 'optimizer_updates': 0,
            'observations': [{'action_tokens': 2} for _ in range(6)], 'evidence_sha256': {},
            'whole_model_backward_observed': False, 'training_quality_qualified': False}
        with patch.object(reader, 'load', return_value=SimpleNamespace(detailed=lambda _: copy.deepcopy(verified))):
            report = reader.assess(job, plan)
            require(report['complete_cycle_mechanics_supported'] and report['whole_cycle']['learning_updates_per_parent_second'] is None
                and report['whole_cycle']['completed_attempt_action_tokens_per_parent_second'] == 4.
                and not report['whole_cycle_performance_qualified'] and not report['current_whole_model_backward_numerically_qualified']
                and report['original_saved_onpolicy_status'] == 'FAILED_UNCHANGED', 'Honest zero-step/source scope lost')
            checks.append('complete zero-variance lifecycle remains no useful step/no numerical or quality promotion')
            verified['status'] = 'partial_cycle_retained'
            verified['optimizer_updates'] = None
            report = reader.assess(job, plan)
            require(not report['complete_cycle_mechanics_supported'] and report['whole_cycle']['learning_updates_per_parent_second'] is None,
                'Partial lifecycle promoted')
            checks.append('partial outcome cannot claim completed cycle or learning throughput')
    require('torch' not in sys.modules and 'pynvml' not in sys.modules and 'numpy' not in sys.modules, 'Framework/GPU imports')
    checks.append('stdlib only no current job/source archives/outputs/arrays read')
    prep = HERE / 'e2b-grpo-session-readout-resume-20261008-preparation-v1.json'
    report = {'schema': 'e2b_GRPO_resume_readout_CPU_proof_v1', 'status': 'PASS', 'checks': checks,
        'check_count': len(checks), 'reader_sha256': reader.sha(reader.__file__), 'preparation_sha256': reader.sha(prep),
        'proof_source_sha256': reader.sha(__file__), 'seconds': time.monotonic() - began,
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
        'current_actual_outcome_reads': 0, 'GPU_calls': 0, 'framework_imports': 0,
        'scope': 'Tiny synthetic current admission/source/role-prefix/completion tests. Existing objective/episode/energy verifier deliberately stubbed for new-scope tests; prior successful arithmetic/reference tests not repeated. Actual full archived closure/HTTP/grader/objective/energy/restore assertions remain admitted readout responsibility.'}
    output = HERE / 'e2b-grpo-session-readout-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'path': str(output), 'sha256': reader.sha(output), 'checks': len(checks)}))


if __name__ == '__main__':
    main()
