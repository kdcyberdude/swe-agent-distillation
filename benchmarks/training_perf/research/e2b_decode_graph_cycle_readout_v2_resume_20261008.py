"""Independent bounded graph-cycle readout; original episode/objective checks reused."""
import argparse
import ast
import copy
import hashlib
import inspect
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
import e2b_decode_graph_cycle_worker_v2_resume_20261008 as worker
import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
import e2b_decode_graph_cycle_admission_resume_20261008 as graph
import e2b_grpo_eight_request_readout_resume_20261008 as inherited
from e2b_offpolicy_admission_v1 import ARITHMETIC, PROTOCOL, load, sha

require, read, pin = inherited.require, inherited.read, inherited.pin
BASIS = HERE / 'e2b_offpolicy_cycle_readout_v1.py'
BASIS_SHA = '418bd1b2cf8c1c3cd10ebd84eec799e3f5be27fb0d90a7e61df2a6345650968f'
UUIDS = [resources.UUID0]
ORDER = 'actor closes before learner update/export; fresh actor reload/resident proof then actor closes before fresh Adam/RNG restore'


def admitted(plan):
    operation = plan['operation']
    require(operation is not None, 'Actual root graph-cycle metadata binding required')
    job = Path(operation['job'])
    preparation = pin(operation['preparation'])
    executed = pin(operation['admitted_plan'])
    manifest = pin(operation['manifest'])
    actual_manifest, launch, receipt = [read(job / name) for name in ('job.json', 'launch.json', 'receipt.json')]
    require(actual_manifest == manifest and job.name == manifest['label'] == receipt['label'] == plan['expected_job_label']
            and sha(job / 'job.json') == launch['job_sha256'] == operation['manifest']['sha256'],
            'Actual root cycle job/manifest/label differs')
    require(preparation['dispatch_admitted'] is False and preparation['default_off'] is True
            and executed['dispatch_admitted'] is True and executed['default_off'] is False,
            'Root actual dispatch admission required')
    require(executed['schema'] == 'e2b_decode_graph_fullcycle_plan_v2'
            and executed['phase_resource_policy'] == resources.POLICY, 'Declared actual GPU0/five-core policy differs')
    for key, value in preparation.items():
        if key not in ('dispatch_admitted', 'default_off', 'source_sha256', 'hold_reason'):
            require(executed[key] == value, 'Protected cycle contract changed: ' + key)
    require({key: value for key, value in executed.items() if key not in preparation} == operation['root_metadata'],
            'Exact actual root metadata differs')
    expected_sources = {**preparation['source_sha256'], operation['preparation']['path']: operation['preparation']['sha256'],
                        **operation['root_sources']}
    require(executed['source_sha256'] == expected_sources
            and manifest['source_sha256'] == launch['source_sha256'] == {
                **expected_sources, operation['admitted_plan']['path']: operation['admitted_plan']['sha256']},
            'Actual cycle source closure changed')
    for digest in set(manifest['source_sha256'].values()):
        require(sha(job / 'sources' / digest) == digest, 'Archived source bytes changed')
    command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(worker.__file__).resolve()),
               '--plan', operation['admitted_plan']['path'], '--output', '{output}', '--run']
    require(manifest['command'] == command and launch['command'] == receipt['command']
            == [part.replace('{output}', str(job / 'worker')) for part in command],
            'Actual unchanged worker argv differs')
    require(manifest['kind'] == 'diagnostic' and manifest['dispatch_allowed'] is True
            and manifest['diagnostic_timing'] is True and manifest['environment'] == {}
            and manifest['controlled_performance_comparison'] is False and manifest['automatic_promotion'] is False
            and manifest['candidate_state'] == 'provisional' and manifest['optimization_protocol'] == PROTOCOL,
            'Explicit provisional diagnostic scope differs')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0]
            and launch['uuids'] == UUIDS and launch['cores'] == sorted(launch['cores']) and len(set(launch['cores'])) == 5
            and manifest['cpu_threads'] == 5 and manifest['worker_threads'] == 2 and manifest['max_ram_gib'] == 64
            and manifest['timeout_seconds'] == 1320 and manifest['max_gpu_memory_mib'] == {'0': 30000},
            'Physical GPU/CPU/RAM/lifetime caps differ')
    require(launch['environment']['CUDA_VISIBLE_DEVICES'].split(',') == UUIDS
            and launch['environment']['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
            and all(launch['environment'][key] == '2' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')),
            'Actual device/math thread environment differs')
    require(receipt['reason'] == 'completed' and receipt['exit_code'] in (0, 1) and not receipt['timed_out']
            and not receipt.get('resource_violation') and math.isfinite(receipt['wall_seconds'])
            and 0 < receipt['wall_seconds'] <= 1320, 'Queue resource/cost failure retained')
    require(read(job / 'worker/executed-plan.json') == executed, 'Executed cycle plan differs')
    packet = read(job / 'worker/prepared-packet.json')
    actual_route = resources.route(launch['cores'])
    require(packet == {**executed['packet'], 'source_sha256': executed['source_sha256'],
        'phase_resource_route': actual_route, 'gpus': [0], 'server_cores': actual_route['actor'],
        'learner_cores': actual_route['learner'], 'collector_cores': actual_route['collector']},
            'Actual original prepared packet or source projection changed')
    normalized = graph.normalized(resources.project(packet))
    graphics = inherited.committed_packet(job, normalized)
    controller = read(job / 'worker/graph-cycle-controller.json')
    require(controller['schema'] == 'e2b_graph_fullcycle_controller_v2'
            and controller['worker_sha256'] == executed['worker_sha256'] == expected_sources[str(Path(worker.__file__).resolve())]
            and controller['plan_sha256'] == operation['admitted_plan']['sha256']
            and controller['allocated_cores'] == launch['cores']
            and controller['actual_phase_resource_route'] == actual_route
            and controller['physical_gpus'] == [0] and controller['learner_device_changed'] is True
            and controller['learner_numerical_qualified'] is False
            and controller['original_parent_seconds'] == 1200 and controller['controller_seconds'] == 1290
            and 0 < controller['complete_controller_wall_seconds'] <= 1290
            and controller['protocol'] == PROTOCOL and controller['original_onpolicy_failure'] == 'FAILED_UNCHANGED'
            and all(controller[key] is False for key in ('sampling_or_objective_changes', 'performance_qualified',
                    'quality_qualified', 'automatic_promotion')), 'Actual controller/source/scope/cost differs')
    return job, executed, packet, controller, launch, receipt, graphics


def basis_source(basis):
    """Only routing differs; semantic/state/objective/energy body stays original."""
    require(sha(BASIS) == BASIS_SHA, 'Frozen independent cycle verifier changed')
    code = inspect.getsource(basis.detailed)
    changes = (
        ("worker = job/'worker'", "worker = job/'worker/cycle'"),
        ("packet_path = receipt['command'][receipt['command'].index('--packet')+1]\n    packet = read(job/'sources'/manifest['source_sha256'][packet_path])",
         "packet = _actual_prepared_packet"),
        ("manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0, 2]",
         "manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0]"),
        ('for i in (0, 2)', 'for i in (0,)'),
    )
    for before, after in changes:
        require(code.count(before) == 1, 'Unique immutable readout routing/resource seam changed')
        code = code.replace(before, after)
    return code, changes



def phase_roles(directory, launch, route):
    # The original start/session/uid/parent/adoption verifier is unchanged;
    # its sole fixed role-core expression becomes the actual declared route.
    code = inspect.getsource(inherited.roles)
    before = "list(range(8)) if label in ('actor0', 'actor1') else (\n                list(range(8, 12)) if label in ('update', 'restore') else [12, 13])"
    after = "_route['actor'] if label in ('actor0', 'actor1') else (_route['learner'] if label in ('update', 'restore') else _route['collector'])"
    require(code.count(before) == 1, 'Unique source-bound role-core expression changed')
    namespace = {**vars(inherited), '_route': route}
    exec(compile(code.replace(before, after), __file__ + ':actual phase role cores', 'exec'), namespace)
    return namespace['roles'](directory, launch)


def assess(plan):
    job, executed, packet, controller, launch, receipt, graphics = admitted(plan)
    directory = job / 'worker/cycle'
    roles = phase_roles(directory, launch, packet['phase_resource_route'])
    parent_path = directory / 'full-cycle-parent.json'
    result = {'schema': 'e2b_graph_fullcycle_independent_readout_v2', 'status': 'PARTIAL_GRAPH_CYCLE_FAILURE_RETAINED',
              'GPU_receipt': receipt, 'controller': controller, 'CPU_roles': roles,
              'phase_resource_route': packet['phase_resource_route'], 'learner_physical_GPU': 0,
              'learner_GPU_capability': [12, 0], 'SM89_learner_numerical_evidence_inherited': False,
              'genuine_GRPO_training_qualified': False,
              'graphics_epoch_binding': graphics, 'original_saved_onpolicy_status': 'FAILED_UNCHANGED',
              'performance_qualified': False, 'quality_qualified': False, 'automatic_promotion': False,
              'complete_cycle_mechanics_supported': False,
              'scope': 'Original task/K6/eight-step actual-q cycle; provisional token surrogate. No unbiased trajectory/onpolicy repair, controlled speed, equivalent quality or full-model numerical qualification.'}
    if not parent_path.exists():
        return {**result, 'status': 'NO_PARENT_REPORT_FAILURE_RETAINED'}
    parent = read(parent_path)
    require(parent['resource_route_schema'] == 'e2b_graph_cycle_phase_resource_v2'
            and parent['phase_resource_policy'] == resources.POLICY
            and parent['phase_resource_route'] == packet['phase_resource_route']
            and parent['learner_device_changed'] is True
            and parent['learner_SM89_numerical_evidence_inherited'] is False
            and parent['learner_whole_model_numerical_qualified'] is False
            and parent['same_card_actor_learner_simultaneously_resident'] is False
            and parent['lifecycle_order'] == ORDER and parent['graph_cycle_binding'] == graph.binding()
            and parent['graph_actor_qualification'] == executed['graph_actor_qualification']
            and parent['graph_cycle_arithmetic_changes'] is False and parent['whole_cycle_speed_qualified'] is False
            and parent['cycle_id'] == packet['cycle_id'] and 0 < parent['complete_parent_wall_seconds'] <= 1200
            and parent['peak_process_RSS_bytes'] <= 56 * 2 ** 30 and parent['Docker_memory_cap_bytes'] == 8 * 2 ** 30,
            'Original parent/closure/arithmetic/resource scope differs')
    basis = load(BASIS, '_e2b_graph_original_semantic_readout')
    basis.sha = sha
    require(parent['board_energy']['gpu_uuids'] == UUIDS, 'Actual energy must cover sole physicalGPU0')
    original_episode = basis.episode
    graph_calls, step_receipts = [], []

    def episode(record, runtime_packet, core):
        step_receipts.append(inherited.step_budget(record, runtime_packet))
        for call in record['density_calls']:
            observed = graph.graph_observation(call)
            counts = inherited.committed(graph.project_witness(call), runtime_packet['identity'])
            graph_calls.append({'attempt_index': record['attempt_index'], **counts, **observed})
        return original_episode(record, runtime_packet, core)

    basis.episode = episode
    code, seams = basis_source(basis)
    namespace = {**vars(basis), '_actual_prepared_packet': packet}
    exec(compile(code, str(BASIS) + ':actual-worker-packet-routing', 'exec'), namespace)
    semantic = namespace['detailed'](job)
    complete = semantic['status'] == 'full_cycle_mechanics_supported'
    closures = [phase for phase in parent['phases'] if phase['phase'] in ('actor_close_before_update', 'actor_close_before_restore')]
    for phase in closures:
        require(phase['GPU0_owned_actor_absent'] is True and phase['no_model_overlap'] is True
                and phase['actor_exit_code'] is not None and type(phase['actor_pid']) is int
                and phase['actor_pid'] in phase['known_owned_pids'] and phase['seconds'] >= 0,
                'Owned actor closure receipt differs')
    if complete:
        labels = ['actor0', *[f'collector{i}' for i in range(6)], 'update', 'actor1', 'restore']
        require(controller['status'] == 'ORIGINAL_GRAPH_FULLCYCLE_RETURNED' and controller['fullcycle_returned'] is True
                and receipt['exit_code'] == 0 and roles['receipt_present'] and roles['labels'] == labels
                and [phase['phase'] for phase in closures] == ['actor_close_before_update', 'actor_close_before_restore']
                and not (directory / 'cpu-partition-rejection.json').exists()
                and parent['cycle']['fresh_attempts'] == parent['cycle']['new_tool_attempts'] == 6,
                'All original roles/6realattempts and both actor closures required for completion')
        require(sum(call['actual_replays'] for call in graph_calls) > 0,
                'Completed graph cycle had no actual graph decode')
    actions = sum(observation['action_tokens'] for observation in semantic['observations'])
    require(sum(call['committed_actions'] for call in graph_calls) == actions,
            'Every completed actual action must bind one non-discarded sampled call')
    rewards = [observation['reward'] for observation in semantic['observations']]
    informative = complete and len(rewards) == 6 and len(set(rewards)) > 1
    result.update(status='ORIGINAL_GRAPH_FULLCYCLE_MECHANICS_SUPPORTED' if complete else 'PARTIAL_GRAPH_CYCLE_FAILURE_RETAINED',
        complete_cycle_mechanics_supported=complete, original_semantic_readout=semantic,
        every_completed_episode_graph_and_density_calls=graph_calls, eight_step_episode_receipts=step_receipts,
        owned_actor_closure_receipts=closures, genuine_nonzero_variance_group_observed=informative,
        objective_preserving_nonzero_update_mechanics_supported=(informative and semantic['optimizer_updates'] == 1
            and semantic['whole_model_backward_observed'] and semantic['fresh_restore_verified']),
        optimizer_updates=semantic['optimizer_updates'], fresh_restore_verified=semantic['fresh_restore_verified'],
        wholecycle={'queue_wall_seconds': receipt['wall_seconds'], 'controller_wall_seconds': controller['complete_controller_wall_seconds'],
            'parent_wall_seconds': parent['complete_parent_wall_seconds'], 'completed_actual_action_tokens': actions,
            'completed_action_tokens_per_parent_second': actions / parent['complete_parent_wall_seconds'],
            'time_or_energy_to_equivalent_quality': None, 'controlled_performance_comparison': False},
        reused_independent_semantic_source={'path': str(BASIS), 'sha256': BASIS_SHA,
            'routing_fork_sha256': hashlib.sha256(code.encode()).hexdigest(), 'seams': [list(pair) for pair in seams]},
        full_model_arithmetic_numerically_qualified=False,
        old_two_step_or_timeout_is_speed_comparator=False,
        evidence_sha256={**semantic['evidence_sha256'], str(parent_path): sha(parent_path),
            str(job / 'worker/graph-cycle-controller.json'): sha(job / 'worker/graph-cycle-controller.json')})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'default_off', 'GPU_calls': 0, 'framework_imports': 0, 'future_outcome_reads': 0}))
        return
    require(args.plan and args.output and not args.output.exists(), 'Fresh source-admitted CPU output required')
    plan = read(args.plan)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['reader_sha256'] == sha(__file__) and 0 < len(os.sched_getaffinity(0)) <= 2,
            'Root CPU readout admission required')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2 ** 30, 2 * 2 ** 30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU graph readout120s')))
    signal.alarm(120)
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned CPU source changed')
    began = time.monotonic()
    result = assess(plan)
    result['CPU'] = {'seconds': time.monotonic() - began, 'affinity': sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'framework_imports': 0, 'GPU_calls': 0, 'reader_sha256': sha(__file__), 'CPU_plan_sha256': sha(args.plan)}
    require(result['CPU']['seconds'] <= 120 and result['CPU']['peak_RSS_bytes'] <= 2 * 2 ** 30
            and not any(name in sys.modules for name in ('torch', 'vllm', 'numpy', 'pynvml')), 'CPU resource/framework bound failed')
    worker.write(args.output, result)
    signal.alarm(0)
    print(json.dumps({'status': result['status'], 'complete': result['complete_cycle_mechanics_supported']}))


if __name__ == '__main__':
    main()
