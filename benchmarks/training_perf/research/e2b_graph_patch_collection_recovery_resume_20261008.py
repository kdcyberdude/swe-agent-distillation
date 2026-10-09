"""Default-off archived attempt4 recovery; original raw-q/terminal math retained."""
import argparse
import ast
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time

from e2b_graph_cycle_resume_epoch_group_resume_20261008 import geometry, pinned, policy, require, sha

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASIS = HERE / 'e2b_offpolicy_cycle_readout_v1.py'
BASIS_SHA = '418bd1b2cf8c1c3cd10ebd84eec799e3f5be27fb0d90a7e61df2a6345650968f'
REGRADER = HERE / 'e2b_graph_patch_collection_regrade_v2_resume_20261008.py'
REGRADER_SHA = '7d630758448960de69c4edb2c519c7f58fe79075d1869b1239e2855c04896030'
POLICY = {'attempt_index': 4, 'seed': 731735, 'CPU_threads': 1, 'RAM_bytes': 2*2**30,
          'worker_seconds': 110, 'external_seconds': 120, 'max_steps': 8,
          'max_output_tokens': 512, 'original_episode_seconds': 120,
          'no_new_rollout_GPU_HTTP_Docker_or_optimizer': True}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def regrade(plan):
    links = plan['canonical_regrade']
    require(links is not None, 'Root-admitted completed canonical regrade required before raw recovery')
    executed, result, receipt = [pinned(links[key]) for key in ('admitted_plan', 'result', 'CPU_receipt')]
    require(executed['dispatch_allowed'] is True and executed['default_off'] is False
            and executed['worker'] == str(REGRADER) and executed['worker_sha256'] == REGRADER_SHA
            and sha(REGRADER) == REGRADER_SHA,
            'Exact append-only canonical verifier source/admission differs')
    require(receipt['schema'] == 'root_observed_external_CPU_completion_v1'
            and receipt['exit_code'] == 0 and receipt['wall_seconds'] is None
            and receipt['command'] == links['CPU_command']
            and receipt['actual_result'] == links['result']
            and receipt['actual_command_cleanup_receipt'] == result['command_receipt']
            and receipt['actual_worker_seconds'] == result['worker_seconds']
            and receipt['owned_container_cleanup_verified'] is True
            and receipt['launch_envelope'] == {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'taskset_CPU': [21],
                'prlimit_address_space_bytes': 2**30, 'timeout_seconds': 180},
            'Exact root-observed bounded canonical CPU completion required; external wall time remains unknown')
    require(result['schema'] == 'e2b_immutable_patch_canonical_regrade_readout_v1'
            and result['status'] == 'CANONICAL_FALSE_REWARD_DETERMINISTIC_PATCH_COLLECTION_REPRODUCED'
            and result['plan_sha256'] == links['admitted_plan']['sha256']
            and result['worker_sha256'] == REGRADER_SHA
            and result['original_patch'] == plan['original_patch']
            and result['old_pytest_log'] == plan['old_pytest_log']
            and result['old_actual_pytest_exit_code_not_retained'] is None
            and result['owned_container_cleanup_verified'] is True
            and result['old_GPU_and_exit1_only_guard_failures_retained'] is True
            and result['raw_density_and_episode_record_recovery_required_before_reuse'] is True
            and result['new_rollouts'] == result['GPU_HTTP_optimizer_calls'] == 0
            and result['K6_update_or_quality_qualified'] is False and result['automatic_promotion'] is False
            and len(result['CPU_affinity']) == 1 and result['worker_seconds'] <= 150
            and result['parent_peak_RSS_bytes'] <= 2**30,
            'Only the newly receipted immutable attempt4 canonical false result qualifies')
    command_receipt = pinned(result['command_receipt'])
    require(command_receipt['original_methods_restored'] is True
            and command_receipt['canonical_result_exported'] is True
            and command_receipt['owned_cleanup']['verified_closed'] is True
            and command_receipt['worker_seconds'] <= 150, 'Canonical owned-container cleanup/cost not closed')
    import e2b_graph_patch_collection_regrade_v2_resume_20261008 as canonical
    verification = result['actual_canonical_verification']
    require(sha(result['new_pytest_log']['path']) == result['new_pytest_log']['sha256'],
            'Actual canonical verifier output changed')
    require(canonical.classify(verification, Path(result['new_pytest_log']['path']).read_text())
            == result['classification'], 'Original new grader classification differs')
    return result, verification


def episode_source(basis):
    require(sha(BASIS) == BASIS_SHA, 'Frozen original raw semantic reader changed')
    code = inspect.getsource(basis.episode)
    before = "(grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') == 1)"
    after = "(grader.get('failure_stage') != 'pytest' or grader.get('pytest_exit_code') == 1 or _qualified_offline_patch(record, grader))"
    require(code.count(before) == 1, 'Unique original collection qualifier source seam changed')
    return code.replace(before, after)


def merge_sources(target, additions):
    for path, digest in additions.items():
        require(path not in target or target[path] == digest, 'Conflicting original capture source links')
        target[path] = digest


def admit(plan, affinity):
    require(plan['policy'] == POLICY and len(affinity) == 1
            and plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['worker_sha256'] == sha(__file__), 'Explicit bounded source-pinned CPU recovery required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES', '') == '', 'Offline recovery cannot expose CUDA devices')


def assess(plan, output):
    admit(plan, os.sched_getaffinity(0))
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Recovery source/raw input changed: '+path)
    earned = pinned(plan['earned0to3'])
    require(earned['schema'] == 'e2b_graph_pending_collectors_independent_readout_v1'
            and earned['status'] == 'PARTIAL_PENDING_COLLECTORS_FAILURE_RETAINED'
            and earned['completed_indices'] == [0, 1, 2, 3]
            and earned['pending_indices'] == [4, 5] and earned['actual_real_rewards'] == [0, 0, 0, 0]
            and earned['original_semantic_readout']['owned_cleanup_verified'] is True,
            'Exact previously earned closed prefix required')
    job = Path(earned['operation']['job'])
    require(str(job) == plan['original_job'], 'Recovery cannot bind another episode epoch')
    require(read(job/'receipt.json') == earned['GPU_receipt'] and earned['GPU_receipt']['exit_code'] == 1,
            'Original failed GPU receipt must remain failed')
    directory = job/'worker/cycle/attempt4'
    require(str(directory) == plan['attempt_directory'] and not (directory/'e2b-episode.json').exists()
            and not (directory/'grader-result.json').exists() and not (directory/'environment-reset.json').exists(),
            'Recovery must not overwrite or double count an original record')
    result, verification = regrade(plan)
    runtime_packet = read(job/'worker/cycle/runtime-packet.json')
    identity = runtime_packet['identity']
    require(policy(identity) == earned['common_policy'] and runtime_packet['cycle_id'] == earned['logical_cycle_id']
            and runtime_packet['seeds'] == list(range(731731, 731737)),
            'Original initial-policy/source/epoch/seeds differ')
    from e2b_offpolicy_admission_v1 import CORE, CORE_SHA, load
    from e2b_public_episode_v1 import segments_from_calls
    require(sha(CORE) == CORE_SHA, 'Original frozen observed-density core changed')
    basis = load(BASIS, '_offline4_original_semantics')
    core = load(CORE, '_offline4_original_density_core')
    calls = [json.loads(line) for line in (directory/'training_calls.jsonl').read_text().splitlines()]
    rollout_id = runtime_packet['cycle_id']+'-attempt4'
    segments, counts = segments_from_calls(calls, identity=identity, rollout_id=rollout_id)
    density = read(directory/'density-calls.json')
    trajectory = read(directory/'trajectory.json')
    info = trajectory['info']
    require(info['config']['agent']['step_limit'] == 8 and info['config']['model']['model_kwargs']['seed'] == 731735
            and info['exit_status'] in ('Submitted', 'LimitsExceeded', 'RepeatedFormatError')
            and isinstance(info['submission'], str) and len(calls) == len(density) == 8,
            'Normally closed eight-step original task trajectory required')
    require(any(m.get('extra', {}).get('actions') for m in trajectory['messages'])
            and any(m.get('role') == 'tool' for m in trajectory['messages']), 'Actual tool attempt absent')
    resident_source = HERE/'e2b_public_episode_worker_v1.py'
    resident_ast = next(node for node in ast.parse(resident_source.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'resident_matches')
    resident_namespace = {'require': require}
    exec(compile(ast.Module(body=[resident_ast], type_ignores=[]), str(resident_source), 'exec'), resident_namespace)
    resident_matches = resident_namespace['resident_matches']
    gates = []
    for index in (0, 1):
        path = directory.parent/(directory.name+'-actor-gate'+str(index)+'.json')
        gate = read(path)
        response = json.loads(gate['response_utf8'])
        require(len(response['results']) == 1 and resident_matches(response['results'][0], identity),
                'Archived actual pre/post resident identity failed')
        gates.append({'path': str(path), 'sha256': sha(path)})
    phase = next(p for p in earned['original_semantic_readout']['phase_board_energy']['exclusive_phases']
                 if p['phase'] == 'collector4')
    require(phase['completed'] is False and phase['error'] == 'ValueError: collector4 child failed'
            and 0 < phase['wall_seconds'] <= 120, 'Original collector interval is not a120s completed episode bound')
    output.mkdir(parents=True, exist_ok=False)
    reset_path, grader_path = output/'recovered-reset-source.json', output/'canonical-grader-result.json'
    reset = {'snapshot_sha256': identity['snapshot_sha256'], 'environment_reset_id': str(directory.resolve()),
             'source_bound_pre_acting_reset_guard': True, 'new_reset_performed': False,
             'evidence': 'Original source-pinned snapshot SHA check, start_workspace, and git HEAD==original task base_commit guard precede run_mini; actual archived captures prove control passed those guards. Reset scalar was not serialized before the old qualification rejection.'}
    write(reset_path, reset); write(grader_path, verification)
    direct = {}
    for call in density:
        merge_sources(direct, call['direct_source_sha256'])
    sources = [HERE/'e2b_public_episode_v1.py', HERE/'e2b_public_episode_v2.py',
        HERE/'e2b_offpolicy_parent_v4.py', HERE/'e2b_eight_step_collector_v2_resume_20261008.py',
        HERE/'e2b_chat_capture_eight_request_resume_20261008.py', ROOT/'benchmarks/run_one.py',
        ROOT/'benchmarks/resum_context.py', directory/'density-calls.json', directory/'training_calls.jsonl',
        directory/'trajectory.json', directory/'agent.patch', directory/'context_stats.json',
        reset_path, grader_path, HERE/'e2b-fastapi14301-upstream-commit-v1.json',
        ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json',
        ROOT/'data/snapshots/fastapi_14301.tgz', resident_source,
        directory.parent/(directory.name+'-capture-route.json')]
    for path in sources:
        merge_sources(direct, {str(path): sha(path)})
    merge_sources(direct, {gate['path']: gate['sha256'] for gate in gates})
    merge_sources(direct, {result['command_receipt']['path']: result['command_receipt']['sha256']})
    record = {'task_id': runtime_packet['task_id'], 'rollout_id': rollout_id,
        'cycle_id': runtime_packet['cycle_id'], 'attempt_index': 4, 'seed': 731735,
        'actor_identity': identity, 'policy_version': identity['policy_version'],
        'policy_base': identity['base_model'], 'policy_precision': identity['precision'],
        'policy_checkpoint': identity['policy_checkpoint'], 'base_checkpoint_sha256': identity['base_checkpoint_sha256'],
        'environment_reset_id': str(directory.resolve()), 'reset_observed': True,
        'snapshot_sha256': identity['snapshot_sha256'], 'tool_attempt': True,
        'reward': float(verification['resolved']), 'reward_source': 'grader:2026-09-25-dependency-era-v5',
        'segments': segments, 'request_token_counts': counts, 'density_calls': density,
        'episode': {'exit': {'exit_status': info['exit_status'], 'submission': info['submission']},
                    'model_calls': len(calls), 'context_window_retries': [], 'context_management': read(directory/'context_stats.json')},
        'verification': verification, 'complete_episode_seconds': phase['wall_seconds'],
        'complete_episode_seconds_is_original_parent_interval_upper_bound': True,
        'diagnostic_limits': {'max_output_tokens': 512, 'max_steps': 8, 'tool_seconds': 30},
        'direct_source_sha256': direct, 'quality_qualification': False,
        'balanced_32k_boundary_qualified': False,
        'offline_recovery': {'canonical_regrade': plan['canonical_regrade'],
            'original_failed_GPU_receipt': earned['operation']['job']+'/receipt.json',
            'old_exit1_only_qualification_failure_retained': True, 'actual_new_grader_reward_unchanged': True,
            'original_raw_capture_epoch_unchanged': True, 'original_episode_record_was_missing': True,
            'new_rollouts_GPU_HTTP_Docker_or_optimizer_calls': 0}}
    routes = {directory/'grader-result.json': grader_path, directory/'environment-reset.json': reset_path}
    def routed_read(path):
        return read(routes.get(Path(path), Path(path)))
    def qualified(row, grader):
        return row is record and grader == verification and row['offline_recovery']['canonical_regrade'] == plan['canonical_regrade']
    namespace = {**vars(basis), 'read': routed_read, '_qualified_offline_patch': qualified}
    exec(compile(episode_source(basis), str(BASIS)+':specific-offline4-qualification', 'exec'), namespace)
    semantic = namespace['episode'](record, runtime_packet, core)
    import e2b_decode_graph_cycle_admission_resume_20261008 as graph
    import e2b_grpo_eight_request_readout_resume_20261008 as eight
    steps = eight.step_budget(record, runtime_packet)
    graph_calls = [{'attempt_index': 4, **graph.graph_observation(call),
                    **eight.committed(graph.project_witness(call), identity)} for call in density]
    summary = geometry(record, 4, identity, runtime_packet['cycle_id'])
    record_path = output/'recovered-e2b-episode.json'
    write(record_path, record)
    return {'schema': 'e2b_graph_archived_patch_collection_recovery_v1',
        'status': 'ARCHIVED_REAL_ATTEMPT4_CANONICAL_FALSE_AND_ALL_RAW_Q_RECOVERED',
        'worker_sha256': sha(__file__), 'earned0to3': plan['earned0to3'],
        'canonical_regrade': plan['canonical_regrade'], 'original_GPU_receipt_status': 'FAILED_RETAINED',
        'recovered_record': {'path': str(record_path), 'sha256': sha(record_path)}, 'record_summary': summary,
        'same_actual_actor_epoch': identity, 'common_policy': earned['common_policy'],
        'logical_cycle_id': earned['logical_cycle_id'], 'original_semantic_checks': semantic,
        'eight_step_checks': steps, 'all_graph_and_committed_calls': graph_calls,
        'actual_resident_gates': gates, 'recovery_file_routes': {str(k): str(v) for k, v in routes.items()},
        'record_counted_once': True, 'new_rollouts_GPU_HTTP_Docker_or_optimizer_calls': 0,
        'original_8192_learner_guard_unchanged': True, 'whole_cycle_or_update_or_quality_qualified': False,
        'automatic_promotion': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path); args = parser.parse_args()
    if not args.run:
        print(json.dumps({'dispatch_admitted': False, 'framework_GPU_HTTP_Docker_calls': 0})); return
    require(args.plan and args.output and not args.output.exists(), 'Fresh exact recovery admission/output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Offline recovery110s')))
    signal.setitimer(signal.ITIMER_REAL, 110)
    result = assess(read(args.plan), args.output)
    result['plan_sha256'] = sha(args.plan)
    result['CPU'] = {'wall_seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
                     'maximum_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024}
    require(result['CPU']['wall_seconds'] <= 110 and result['CPU']['maximum_RSS_bytes'] <= 2*2**30,
            'Bounded archived recovery cost/RAM exceeded')
    write(args.output/'recovery-result.json', result)
    signal.setitimer(signal.ITIMER_REAL, 0)
    print(json.dumps({'status': result['status'], 'CPU_seconds': result['CPU']['wall_seconds']}))


if __name__ == '__main__':
    main()
