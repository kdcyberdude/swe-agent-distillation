"""Prospective pending5-only CPU readout; earned0..4 authorities reused unchanged."""
import argparse
import inspect
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time

from e2b_graph_cycle_resume_epoch_group_resume_20261008 import geometry, pinned, policy, require, sha
from e2b_graph_cycle_resume_prefix5_resume_20261008 import validate_prefix
from e2b_graph_cycle_resume_pending5_collector_resume_20261008 import PREFIX

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKER = HERE / 'e2b_graph_cycle_resume_pending5_collector_resume_20261008.py'


def read(path):
    return json.loads(Path(path).read_text())


def admitted(plan):
    operation = plan['operation']
    require(operation is not None, 'Exact root pending-collector operation required')
    prep, executed, manifest = [pinned(operation[key]) for key in ('preparation', 'admitted_plan', 'manifest')]
    job = Path(operation['job'])
    queued, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(queued == manifest and job.name == manifest['label'] == receipt['label'] == plan['expected_job_label']
            and sha(job / 'job.json') == launch['job_sha256'] == operation['manifest']['sha256'],
            'Exact actual queue admission changed')
    require(prep['dispatch_admitted'] is False and prep['default_off'] is True
            and executed['dispatch_admitted'] is True and executed['default_off'] is False,
            'Explicit root collector-only dispatch required')
    for key, value in prep.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256', 'hold_reason', 'root_source_admission'):
            require(executed[key] == value, 'Protected collector-only contract changed: ' + key)
    extras = {key: value for key, value in executed.items() if key not in prep}
    require(extras == operation['root_metadata'] and executed['root_source_admission'] == operation['root_source_admission'],
            'Exact root admission metadata differs')
    sources = {**prep['source_sha256'], operation['preparation']['path']: operation['preparation']['sha256'],
               **operation['root_sources']}
    admission = operation['root_source_admission']
    require(sources.get(admission['path']) == admission['sha256'] == sha(admission['path']),
            'Root source admission receipt missing or changed')
    require(executed['source_sha256'] == sources and manifest['source_sha256'] == launch['source_sha256']
            == {**sources, operation['admitted_plan']['path']: operation['admitted_plan']['sha256']},
            'Exact archived executable/proof closure differs')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source changed')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(WORKER), '--plan',
               operation['admitted_plan']['path'], '--output', '{output}', '--run']
    require(manifest['command'] == command and launch['command'] == receipt['command']
            == [s.replace('{output}', str(job / 'worker')) for s in command], 'Actual continuation argv differs')
    require(manifest['kind'] == 'diagnostic' and manifest['dispatch_allowed'] is True
            and manifest['diagnostic_timing'] is True and manifest['environment'] == {}
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0]
            and launch['uuids'] == ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4']
            and manifest['cpu_threads'] == 5 and manifest['worker_threads'] == 2
            and len(set(launch['cores'])) == 5 and manifest['max_ram_gib'] == 64
            and manifest['timeout_seconds'] == 1320 and manifest['max_gpu_memory_mib'] == {'0': 30000},
            'GPU0/5CPU/64GiB/1320s original resource envelope changed')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'] == launch['uuids'][0]
            and launch['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(launch['environment'][key] == '2' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Actual CUDA/CPU thread environment differs')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] in (0, 1) and not receipt['timed_out']
            and not receipt.get('resource_violation') and math.isfinite(receipt['wall_seconds'])
            and 0 < receipt['wall_seconds'] <= 1320, 'Actual cost/resource failure retained')
    require(read(job / 'worker/executed-plan.json') == executed, 'Actual executed plan differs')
    return job, executed, launch, receipt


def assess(plan):
    job, executed, launch, receipt = admitted(plan)
    from e2b_offpolicy_admission_v1 import load
    import e2b_decode_graph_cycle_readout_v2_resume_20261008 as inherited
    import e2b_decode_graph_cycle_admission_resume_20261008 as graph
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    prefix = validate_prefix(pinned(executed['earned_prefix']))
    directory = job / 'worker/cycle'
    route = resources.route(launch['cores'])
    packet = read(job / 'worker/prepared-packet.json')
    require(packet == {**executed['packet'], 'source_sha256': executed['source_sha256'],
        'phase_resource_route': route, 'gpus': [0], 'server_cores': route['actor'],
        'learner_cores': route['learner'], 'collector_cores': route['collector']}, 'Actual five-role packet differs')
    graphics = inherited.inherited.committed_packet(job, graph.normalized(resources.project(packet)))
    roles = inherited.phase_roles(directory, launch, route)
    require(not any(label in ('update', 'restore', 'actor1') for label in roles['labels']),
            'Collector-only job attempted a learner or reload')
    controller = read(job / 'worker/pending-collectors-controller.json')
    require(controller['schema'] == 'e2b_graph_pending5_collector_controller_v1'
            and controller['worker_sha256'] == executed['worker_sha256'] == sha(WORKER)
            and controller['plan_sha256'] == plan['operation']['admitted_plan']['sha256']
            and controller['pending_indices'] == [5] and controller['allocated_cores'] == launch['cores']
            and controller['actual_phase_resource_route'] == route
            and controller['collector_only'] is True and controller['learner_ceiling_modified'] is False
            and controller['full_K6_or_update_qualified'] is False and controller['automatic_promotion'] is False
            and 0 < controller['controller_wall_seconds'] <= 1290, 'Actual collector-only runtime differs')
    parent = read(directory / 'full-cycle-parent.json')
    require(parent['collector_only_schema'] == 'e2b_graph_pending5_collector_parent_v1'
            and parent['collector_only'] is True and parent['full_K6_or_update_qualified'] is False
            and parent['earned_prefix'] == executed['earned_prefix'] and parent['planned_new_indices'] == [5]
            and parent['inherited_fullcycle_metadata_is_lineage_only'] is True
            and parent['phase_resource_policy'] == resources.POLICY and parent['phase_resource_route'] == route
            and parent['source_sha256'] == executed['source_sha256']
            and 0 < parent['complete_parent_wall_seconds'] <= 1200
            and parent['peak_process_RSS_bytes'] <= 56 * 2**30 and parent['Docker_memory_cap_bytes'] == 8 * 2**30,
            'Original parent ownership/cap/collector-only scope differs')
    basis = load(inherited.BASIS, '_pending3_original_episode_reader')
    require(sha(inherited.BASIS) == inherited.BASIS_SHA, 'Original semantic reader changed')
    basis.sha = sha
    episode_original = basis.episode
    graph_calls, step_receipts = [], []

    def episode(record, runtime_packet, core):
        require(record['attempt_index'] in (5,), 'Already earned0..4 recollected')
        step_receipts.append(inherited.inherited.step_budget(record, runtime_packet))
        for call in record['density_calls']:
            observation = graph.graph_observation(call)
            counts = inherited.inherited.committed(graph.project_witness(call), runtime_packet['identity'])
            graph_calls.append({'attempt_index': record['attempt_index'], **counts, **observation})
        return episode_original(record, runtime_packet, core)

    basis.episode = episode
    code, _ = inherited.basis_source(basis)
    namespace = {**vars(basis), '_actual_prepared_packet': packet}
    exec(compile(code, str(inherited.BASIS) + ':collector-only-routing', 'exec'), namespace)
    semantic = namespace['detailed'](job)
    runtime_packet = read(directory / 'runtime-packet.json')
    require(policy(runtime_packet['identity']) == prefix['common_policy']
            and runtime_packet['identity']['actor_worker_pid'] not in {e['actor_identity']['actor_worker_pid'] for e in prefix['epochs']},
            'Fresh actor initial-policy or archived epoch binding changed')
    epoch_id = sha(job / 'receipt.json')
    rows = []
    for path in sorted(directory.glob('attempt*/e2b-episode.json')):
        record = read(path)
        summary = geometry(record, record['attempt_index'], runtime_packet['identity'], prefix['logical_cycle_id'])
        require(summary['attempt_index'] in (5,), 'Duplicate/foreign continuation index')
        rows.append({**summary, 'record': {'path': str(path), 'sha256': sha(path)},
                     'epoch_id': epoch_id, 'actor_identity': runtime_packet['identity']})
    require([row['attempt_index'] for row in rows] == [5][:len(rows)], 'Missing/duplicate continuation prefix')
    complete = parent['status'] == 'collector_only_pass'
    if complete:
        require(receipt['exit_code'] == 0 and controller['collector_only_returned'] is True
                and controller['status'] == 'PENDING5_COLLECTOR_ONLY_RETURNED'
                and semantic['owned_cleanup_verified'] is True and roles['labels'] == ['actor0', 'collector5']
                and len(rows) == 1 and not (directory / 'cpu-partition-rejection.json').exists(),
                'Completed pending collectors require the pending5 earned record/closed owners')
    combined = [*prefix['records'], *rows]
    require(len({r['attempt_index'] for r in combined}) == len({r['seed'] for r in combined})
            == len({r['reset_id'] for r in combined}) == len({r['rollout_id'] for r in combined}) == len(combined),
            'Earned attempt counted twice')
    return {'schema': 'e2b_graph_pending5_collector_independent_readout_v1',
            'status': 'SIX_REAL_ATTEMPTS_MULTI_EPOCH_RECORDS_CLOSED' if complete else 'PARTIAL_PENDING5_COLLECTOR_FAILURE_RETAINED',
            'operation': plan['operation'], 'GPU_receipt': receipt, 'original_semantic_readout': semantic,
            'CPU_roles': roles, 'graphics_epoch_binding': graphics, 'new_graph_and_committed_calls': graph_calls,
            'eight_step_receipts': step_receipts, 'earned_prefix': executed['earned_prefix'],
            'epochs': [*prefix['epochs'], {'epoch_id': epoch_id, 'actor_identity': runtime_packet['identity'],
                'GPU_receipt': {'path': str(job / 'receipt.json'), 'sha256': epoch_id},
                'closed_owned_cleanup_verified': semantic['owned_cleanup_verified']}],
            'common_policy': prefix['common_policy'], 'logical_cycle_id': prefix['logical_cycle_id'],
            'records': combined, 'completed_indices': [r['attempt_index'] for r in combined],
            'pending_indices': [i for i in range(6) if i not in {r['attempt_index'] for r in combined}],
            'actual_real_rewards': [r['reward'] for r in combined],
            'genuine_nonzero_variance_group_observed': complete and len({r['reward'] for r in combined}) > 1,
            'learner_ceiling_admitted': False, 'optimizer_updates': None, 'fresh_restore_verified': False,
            'original_onpolicy_failure': 'FAILED_UNCHANGED', 'protocol': packet['optimization_protocol'],
            'full_model_accuracy_or_quality_qualified': False, 'wholecycle_performance_qualified': False,
            'automatic_promotion': False, 'original_prefix_failed_receipt_retained': True,
            'energy_scope': 'New collector interval and old earned prefix reported separately; include both before future full-cycle time/energy. No learner/reload/quality-target energy claim.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_allowed': False, 'framework_calls': 0, 'GPU_calls': 0}))
        return
    require(args.plan and args.output and not args.output.exists(), 'Fresh admitted CPU plan/output required')
    plan = read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['reader_sha256'] == sha(__file__) and len(os.sched_getaffinity(0)) <= 2, 'Exact CPU readout admission required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Pending readout110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    result = assess(plan)
    result['CPU'] = {'wall_seconds': time.monotonic() - began, 'CPU_affinity': sorted(os.sched_getaffinity(0)),
                     'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                     'framework_GPU_HTTP_calls': 0}
    require(result['CPU']['wall_seconds'] <= 110 and result['CPU']['peak_RSS_bytes'] <= 2 * 2**30,
            'Bounded CPU readout resource limit exceeded')
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == '__main__':
    main()
