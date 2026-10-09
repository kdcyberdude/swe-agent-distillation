"""Default-off CPU readout of the current bounded actual-q GRPO lifecycle.

The existing independent episode/objective/energy verifier is reused unchanged.
This adds exact current queue/source/CPU-role admission and whole-cycle scope.
Neither a zero-variance cycle nor a partial cycle certifies training quality.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from e2b_offpolicy_admission_v1 import ARITHMETIC, PROTOCOL, load, require, sha


def read(path):
    path = Path(path)
    require(path.stat().st_size <= 64 * 2**20, 'Readout metadata exceeds64MiB')
    return json.loads(path.read_text())


def pin(link):
    require(sha(link['path']) == link['sha256'], 'Frozen readout dependency changed: ' + link['path'])
    return read(link['path'])


def admission(job, plan):
    expected = plan['expected']
    manifest, launch, receipt = [read(job / n) for n in ('job.json', 'launch.json', 'receipt.json')]
    require(str(job) == plan['job'] and job.name == manifest['label'] == receipt['label'] == expected['label'],
            'Exact prospectively selected GRPO job required')
    require(sha(job / 'job.json') == launch['job_sha256'] == expected['manifest']['sha256'],
            'Actual queued manifest changed')
    require(manifest['command'] == expected['command'] and launch['command'] == receipt['command']
            == [arg.replace('{output}', str(job / 'worker')) for arg in manifest['command']],
            'Actual unchanged lifecycle/packet/default-off argv differs')
    require(manifest['source_sha256'] == launch['source_sha256']
            and manifest['decision'] == launch['decision'] == receipt['decision'], 'Queue source/decision differs')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived queue source changed')
    require(manifest['kind'] == 'diagnostic' and manifest['dispatch_allowed'] is True
            and manifest['environment'] == {} and manifest['diagnostic_timing'] is True
            and manifest['controlled_performance_comparison'] is False and manifest['automatic_promotion'] is False
            and manifest['candidate_state'] == 'provisional' and manifest['optimization_protocol'] == PROTOCOL,
            'Explicit provisional parallel diagnostic dispatch required')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0, 2]
            and launch['uuids'] == expected['UUIDs'] and launch['cores'] == list(range(14))
            and manifest['cpu_threads'] == 14 and manifest['worker_threads'] == 4
            and manifest['max_ram_gib'] == 64 and manifest['timeout_seconds'] == 1200
            and manifest['max_gpu_memory_mib'] == {'0': 30000, '2': 22528},
            'Original actor/learner/collector partition or GPU/CPU/RAM/time caps differ')
    environment = launch['environment']
    require(environment['CUDA_VISIBLE_DEVICES'].split(',') == expected['UUIDs']
            and environment['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(environment[name] == '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Actual physical-device/math-thread environment differs')
    require(receipt['reason'] == 'completed' and receipt['timed_out'] is False
            and not receipt.get('resource_violation') and receipt['exit_code'] in (0, 1)
            and math.isfinite(receipt['wall_seconds']) and 0 < receipt['wall_seconds'] <= 1200,
            'Original queue cost/resource receipt failed; retain receipt without completion qualification')
    require(manifest['source_sha256'].get(expected['packet']['path']) == expected['packet']['sha256'],
            'Original packet pin changed')
    packet = read(job / 'sources' / expected['packet']['sha256'])
    require(packet['optimization_protocol'] == packet['identity']['optimization_protocol'] == PROTOCOL
            and packet['identity']['arithmetic_mode'] == ARITHMETIC
            and packet['qualification']['original_two_chat_correspondence_status'] == 'FAILED_UNCHANGED'
            and packet['qualification']['training_quality_qualified'] is False
            and packet['learner_sequence_max'] == 8192 and packet['task_id'] == 'fastapi_14301'
            and packet['seeds'] == list(range(731731, 731737)), 'Original protocol/TRAINtask/freshK6/scope differs')
    require(all(manifest['source_sha256'].get(name) == value for name, value in packet['source_sha256'].items()),
            'Queue closure replaced a frozen packet dependency')
    for name in ('entry', 'root_admission'):
        link = expected[name]
        require(manifest['source_sha256'].get(link['path']) == link['sha256'], 'Current entry/root admission missing')
    root = expected['root_admission']
    review = read(job / 'sources' / root['sha256'])
    require(manifest['root_lifecycle_admission'] == root['path']
            and manifest['root_lifecycle_admission_sha256'] == root['sha256']
            and review['status'] == 'ADMITTED_BOUNDED_DIAGNOSTIC_CYCLE'
            and review['packet_sha256'] == expected['packet']['sha256']
            and review['automatic_promotion'] is False and review['training_quality_qualified'] is False,
            'Root lifecycle admission/source scope changed')
    return manifest, launch, receipt, packet


def roles(worker, launch):
    path = worker / 'cpu-partition-bindings.jsonl'
    if not path.exists():
        return {'spawned_groups': 0, 'adopted_owned_bindings': 0, 'receipt_present': False, 'receipt': None}
    require(path.stat().st_size <= 16 * 2**20, 'CPU role receipt exceeds16MiB')
    groups, members, rows, adopted, different = {}, {}, [], 0, 0
    for line in path.read_text().splitlines():
        require(len(line) <= 65536 and len(rows) < 10000, 'CPU role receipt bound exceeded')
        row = json.loads(line)
        if row['binding'] == 'spawned_group':
            keys = ('pid', 'ticks', 'ppid', 'pgid', 'sid', 'uid', 'cores', 'label')
            group = {key: row[key] for key in keys}
            label = group['label']
            expected = list(range(8)) if label in ('actor0', 'actor1') else (
                list(range(8, 12)) if label in ('update', 'restore') else [12, 13])
            require(label in ('actor0', 'actor1', 'update', 'restore') or label in {f'collector{i}' for i in range(6)},
                    'Unrecognized original spawned role')
            require(group['pid'] == group['pgid'] == group['sid'] and group['ppid'] == launch['pid']
                    and type(group['ticks']) is int and group['ticks'] > 0 and group['cores'] == expected
                    and group['sid'] not in groups, 'Spawned start/session/parent/CPU role differs')
            groups[group['sid']] = group
            members[group['pid']] = {key: group[key] for key in ('pid', 'ticks', 'ppid', 'pgid', 'sid', 'uid')}
        else:
            require(row['binding'] in ('live_spawned_session_descendant', 'adopted_anchored_session_descendant'),
                    'Unknown owned-session role evidence')
            identity, group = row['identity'], row['group']
            require(groups.get(identity['sid']) == group
                    and all(identity[key] == group[key] for key in ('sid', 'uid'))
                    and type(identity['ticks']) is int and identity['ticks'] >= group['ticks']
                    and identity['pid'] != group['pid'] and type(identity['pgid']) is int and identity['pgid'] > 0,
                    'Descendant must bind recorded start/session/user group')
            prior = members.get(identity['pid'])
            require(prior is None or all(prior[key] == identity[key] for key in ('ticks', 'sid', 'uid')),
                    'Recorded descendant process identity recycled')
            leader, anchor = row['recorded_leader_current'], row['prior_start_bound_session_anchor']
            require(type(anchor) is bool, 'Prior start-bound session anchor witness missing')
            if row['binding'] == 'live_spawned_session_descendant':
                require(leader is not None and all(leader[key] == group[key] for key in ('pid', 'ticks', 'pgid', 'sid', 'uid')),
                        'Live recorded session leader identity differs')
            else:
                require(leader is None and (identity['pgid'] == group['pgid'] or anchor),
                        'New orphan PGID lacks source-bound prior session anchor')
                adopted += 1
            members[identity['pid']] = identity
            different += int(identity['pgid'] != group['pgid'])
        require(type(row['wall_time_ns']) is int and row['wall_time_ns'] > 0, 'CPU-role timestamp missing')
        rows.append(row)
    return {'spawned_groups': len(groups), 'labels': [g['label'] for g in groups.values()],
            'adopted_owned_bindings': adopted, 'different_PGID_session_bindings': different, 'receipt_present': True,
            'receipt': {'path': str(path), 'sha256': sha(path)},
            'scope': 'Actual recorded spawn/session/start/user and live-leader identity rechecked. Prior member/ancestor anchor and every live thread affinity are source-bound runtime guards; full ancestor tree and continuous thread history are not independently exported.'}


def assess(job, plan):
    _, launch, queue, packet = admission(job, plan)
    worker = job / 'worker'
    binding = roles(worker, launch)
    rejection = read(worker / 'cpu-partition-rejection.json') if (worker / 'cpu-partition-rejection.json').exists() else None
    if not (worker / 'full-cycle-parent.json').exists():
        return {'schema': 'e2b_GRPO_resume_independent_readout_v1', 'status': 'NO_PARENT_REPORT_FAILURE_RETAINED',
                'queue_receipt': queue, 'CPU_role_bindings': binding, 'CPU_role_rejection': rejection,
                'complete_cycle_mechanics_supported': False, 'whole_model_backward_observed': False,
                'original_saved_onpolicy_status': 'FAILED_UNCHANGED', 'automatic_promotion': False,
                'training_quality_qualified': False, 'balanced32k_qualified': False,
                'whole_cycle_performance_qualified': False, 'scope': 'Source/launch admission only; missing parent report cannot complete the goal.'}
    parent = read(worker / 'full-cycle-parent.json')
    require(math.isfinite(parent['complete_parent_wall_seconds']) and 0 < parent['complete_parent_wall_seconds'] <= 1200
            and parent['peak_process_RSS_bytes'] <= 56 * 2**30 and parent['Docker_memory_cap_bytes'] == 8 * 2**30
            and parent['cycle_id'] == packet['cycle_id'], 'Original parent wall/RSS/Docker/cycle scope failed')
    require(parent['lifecycle_order'] == 'original: actor resident during learner update/export; fresh actor reload then fresh Adam/RNG restore'
            and parent['original_onpolicy_correspondence_gate_enforced'] is False,
            'Original lifecycle order or explicit offpolicy identity changed')
    basis = load(plan['basis_reader']['path'], '_e2b_GRPO_resume_independent_basis')
    # The existing verifier hashes the same immutable archives again. Reuse the
    # stat-guarded streaming digest cache rather than loading large proofs twice.
    basis.sha = sha
    result = basis.detailed(job)
    complete = result['status'] == 'full_cycle_mechanics_supported'
    if complete:
        require(binding['receipt_present'] and binding['labels'] == [
            'actor0', *[f'collector{i}' for i in range(6)], 'update', 'actor1', 'restore']
            and rejection is None and parent['cycle']['fresh_attempts'] == parent['cycle']['new_tool_attempts'] == 6,
            'Whole lifecycle requires every original spawned role and no CPU rejection')
    actions = sum(row['action_tokens'] for row in result['observations'])
    parent_seconds = parent['complete_parent_wall_seconds']
    result.update(schema='e2b_GRPO_resume_independent_readout_v1',
        complete_cycle_mechanics_supported=complete, CPU_role_bindings=binding, CPU_role_rejection=rejection,
        failure_lineage=plan['failure_lineage'],
        whole_cycle={'queue_elapsed_seconds': queue['wall_seconds'], 'parent_including_admission_startups_cleanup_seconds': parent_seconds,
            'rollout_update_export_two_reloads_seconds': parent.get('cycle', {}).get('complete_wall_seconds'),
            'completed_actual_action_tokens': actions, 'completed_attempt_action_tokens_per_parent_second': actions / parent_seconds,
            'learning_updates_per_parent_second': result['optimizer_updates'] / parent_seconds if complete and result['optimizer_updates'] else None,
            'controlled_performance_comparison': False, 'parallel_diagnostic_contention': True,
            'time_or_energy_to_equivalent_quality': None},
        original_saved_onpolicy_status='FAILED_UNCHANGED', automatic_promotion=False,
        whole_cycle_performance_qualified=False, physical_limit_proven=False,
        current_whole_model_backward_numerically_qualified=False,
        proof_limit='Actual q/chat/grader/reward/masks/intervals/energy/source and lifecycle records are independently checked. Complete current p/gradient/Adam/RNG proof arrays are not exported; their retained runtime assertions cannot independently qualify whole-model arithmetic or training quality.')
    result['evidence_sha256'].update({str(job / 'launch.json'): sha(job / 'launch.json'), str(plan['expected']['packet']['path']): plan['expected']['packet']['sha256']})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'GPU_calls': 0, 'framework_imports': 0, 'current_outcome_reads': 0}))
        return
    require(args.plan and args.job and args.output, 'Explicit root-admitted readout plan/job/fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('GRPO CPU120s bound')))
    signal.alarm(120)
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    plan = read(args.plan)
    require(plan['schema'] == 'e2b_GRPO_resume_CPU_readout_plan_v1' and plan['dispatch_admitted'] is True
            and plan['default_off'] is False, 'Default-off CPU readout requires explicit root admission')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Readout/helper source changed: ' + path)
    require(sha(plan['basis_reader']['path']) == plan['basis_reader']['sha256'], 'Frozen basis reader source changed')
    report = assess(args.job.resolve(), plan)
    require('torch' not in sys.modules and 'pynvml' not in sys.modules, 'CPU readout imported a GPU/framework library')
    report['CPU_readout'] = {'seconds': time.monotonic() - began, 'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'CPU_affinity': sorted(os.sched_getaffinity(0)), 'GPU_calls': 0, 'framework_imports': 0,
        'reader_sha256': sha(__file__), 'admitted_CPU_plan_sha256': sha(args.plan)}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps({'status': report['status'], 'complete_cycle_mechanics_supported': report['complete_cycle_mechanics_supported'],
        'optimizer_updates': report.get('optimizer_updates'), 'original_saved_onpolicy_status': 'FAILED_UNCHANGED', 'automatic_promotion': False}))


if __name__ == '__main__':
    main()
