"""Bounded retained original-attempt0 verifier; no group or learner admission."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import e2b_offpolicy_cycle_readout_v1 as original
import e2b_offpolicy_admission_v1 as admission
import e2b_next_TRAIN29_group_resume_20261009_v1 as group
import e2b_next_TRAIN29_episode_resume_20261009_v1 as reset_source
import e2b_next_TRAIN29_image_alias_resume_20261009_v1 as image
import e2b_grpo_eight_request_readout_resume_20261008 as transport
import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
import e2b_decode_graph_cycle_admission_resume_20261008 as graph
import e2b_TRAIN29_prompt_tail_guard_resume_20261009_v1 as guard
import e2b_next_TRAIN_summary_projection_seed1_readout_resume_20261008 as summary

JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_TRAIN29_prompt_tail_attempt0_parent_resume_20261009_gpu0_v1'
PLAN = HERE / 'e2b_TRAIN29_prompt_tail_attempt0_admitted_plan_resume_20261009_v1.json'
MANIFEST = HERE / 'e2b_TRAIN29_prompt_tail_attempt0_manifest_admitted_resume_20261009_v1.json'
PRESPEC = HERE / 'e2b_TRAIN29_attempt0_independent_readout_prespec_resume_20261009_v1.json'
OUTPUT = HERE / 'e2b_TRAIN29_attempt0_independent_readout_result_resume_20261009_v1.json'
AP_SHA = '16487f5f66d129e07687985705acf1e7390180c0d577a528be4588399c96e954'
MF_SHA = 'd3089066bce1518fafccef8100ff95db12812496cfba6ad30d5e43880da9fea7'
require = original.require
HASHES = {}
SOURCE_SCOPE = {'verified_small_sources': [], 'inherited_large_or_binary_source_identities': []}


def sha(path):
    path = Path(path).resolve()
    stat = path.stat()
    signature = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if path in HASHES:
        require(HASHES[path][0] == signature, 'Retained file changed after validation: ' + str(path))
        return HASHES[path][1]
    require(stat.st_size <= 64 * 2**20, 'No large archive/model hashing in this bounded reader')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    after = path.stat()
    require(signature == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            'Retained file changed during hashing')
    HASHES[path] = (signature, digest)
    return digest


def read(path):
    path = Path(path)
    require(path.stat().st_size <= 64 * 2**20, 'Retained metadata exceeds prespecified read bound')
    return json.loads(path.read_text())


def ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def function(path, name):
    source = Path(path).read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.get_source_segment(source, node)


def direct_sources(record, packet):
    snapshot = ROOT / 'data/snapshots/fastapi_13713.tgz'
    for path, digest in record['direct_source_sha256'].items():
        if path == str(snapshot):
            require(digest == record['snapshot_sha256'] == packet['identity']['snapshot_sha256']
                    == group.SNAPSHOT_SHA and packet['source_sha256'].get(path) == digest,
                    'Root-admitted original snapshot identity differs')
        else:
            require(sha(path) == digest, 'Actual original-attempt0 direct source changed: ' + path)


def assess():
    require(sha(PLAN) == AP_SHA and sha(MANIFEST) == MF_SHA, 'Exact root actual AP/MF differs')
    plan, manifest, launch, receipt = [read(p) for p in (PLAN, JOB/'job.json', JOB/'launch.json', JOB/'receipt.json')]
    require(manifest == read(MANIFEST) and sha(JOB/'job.json') == launch['job_sha256'] == MF_SHA
            and sha(PLAN) == manifest['source_sha256'][str(PLAN)] and manifest['source_sha256'] == launch['source_sha256'],
            'Actual queue/launch/admitted source closure differs')
    require(receipt['label'] == manifest['label'] == JOB.name and receipt['reason'] == 'completed'
            and receipt['exit_code'] == 0 and receipt['timed_out'] is False and not receipt.get('resource_violation')
            and 0 < receipt['wall_seconds'] <= 1320, 'Actual queue did not close within original cost cap')
    require(launch['command'] == receipt['command'] == [s.replace('{output}', str(JOB/'worker')) for s in manifest['command']]
            and manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0]
            and launch['uuids'] == [resources.UUID0] and len(set(launch['cores'])) == 5
            and manifest['cpu_threads'] == 5 and manifest['worker_threads'] == 2
            and manifest['max_ram_gib'] == 64 and manifest['max_gpu_memory_mib'] == {'0': 30000}
            and manifest['timeout_seconds'] == 1320, 'Exact original allocation/argv/caps differ')
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
            and manifest['dispatch_allowed'] is True and manifest['diagnostic_timing'] is True
            and read(JOB/'worker/executed-plan.json') == plan, 'Actual prospective diagnostic dispatch differs')
    small_suffixes = {'.py', '.json', '.md', '.txt', '.toml', '.cfg', '.ini', '.sh', '.yaml', '.yml'}
    total_small = 0
    for path, digest in manifest['source_sha256'].items():
        p = Path(path)
        archived = JOB/'sources'/digest
        require(archived.exists() and archived.stat().st_size == p.stat().st_size, 'Retained source size/identity missing')
        if p.suffix in small_suffixes and p.stat().st_size <= 8 * 2**20:
            total_small += p.stat().st_size * 2
            require(total_small <= 128 * 2**20 and sha(p) == sha(archived) == digest, 'Small live/archive source differs')
            SOURCE_SCOPE['verified_small_sources'].append({'path': path, 'sha256': digest, 'bytes': p.stat().st_size})
        else:
            SOURCE_SCOPE['inherited_large_or_binary_source_identities'].append({'path': path, 'sha256': digest,
                'bytes': p.stat().st_size, 'independently_rehashed': False})
    directory = JOB/'worker/cycle'
    prepared, runtime, parent = [read(p) for p in (JOB/'worker/prepared-packet.json', directory/'runtime-packet.json', directory/'full-cycle-parent.json')]
    route = resources.route(launch['cores'])
    require(prepared == {**plan['packet'], 'source_sha256': plan['source_sha256'], 'phase_resource_route': route,
        'gpus': [0], 'server_cores': route['actor'], 'learner_cores': route['learner'], 'collector_cores': route['collector']},
        'Prepared original task/resource packet differs')
    group.task_gate(prepared); group.task_gate(runtime)
    require(runtime['source_sha256'] == prepared['source_sha256']
            and {key for key in runtime['identity'] if runtime['identity'][key] != prepared['identity'].get(key)} <= {'actor_worker_pid', 'adapter_id'}
            and runtime['cycle_id'] == 'E2BTRAIN29_PROMPTTAIL_OCT09_ATTEMPT0_DIAG0'
            and runtime['graph_prompt_tail_contract'] == guard.CONTRACT, 'Runtime policy/cycle/protocol differs')
    normalized = graph.normalized(resources.project(prepared))
    graphics = transport.committed_packet(JOB, normalized)
    roles_code = function(transport.__file__, 'roles')
    before = "list(range(8)) if label in ('actor0', 'actor1') else (\n                list(range(8, 12)) if label in ('update', 'restore') else [12, 13])"
    after = "_route['actor'] if label in ('actor0', 'actor1') else (_route['learner'] if label in ('update', 'restore') else _route['collector'])"
    changed = guard.substitute(roles_code, [(before, after)])
    scope = {**vars(transport), '_route': route, 'sha': sha}
    exec(compile(changed, __file__+':original-role-route-only', 'exec'), scope)
    roles = scope['roles'](directory, launch)
    require(roles['receipt_present'] is True and roles['labels'] == ['actor0', 'collector0']
            and not (directory/'cpu-partition-rejection.json').exists(), 'Original attempt0 roles differ')
    controller = read(JOB/'worker/next-TRAIN-collector-controller.json')
    require(controller['schema'] == 'e2b_TRAIN29_attempt0_prompt_tail_controller_v1'
            and controller['status'] == 'ORIGINAL_ATTEMPT0_DIAGNOSTIC_RETURNED'
            and controller['planned_indices'] == [0] and controller['collection_returned'] is True
            and controller['learner_or_optimizer_admitted'] is False and controller['automatic_promotion'] is False
            and controller['allocated_cores'] == launch['cores'] and controller['plan_sha256'] == AP_SHA
            and controller['worker_sha256'] == plan['worker_sha256'] == sha(plan['worker'])
            and 0 < controller['controller_wall_seconds'] <= 1290, 'Actual attempt0 controller differs')
    require(parent['status'] == 'collector_only_pass' and parent['collector_only_schema'] == 'e2b_TRAIN29_attempt0_prompt_tail_parent_v1'
            and parent['planned_new_indices'] == [0] and parent['old_attempts_reused'] is False
            and parent['one_actor_epoch_expected_for_attempt0'] is True and parent['fullcycle_or_update_or_quality_qualified'] is False
            and parent['source_sha256'] == plan['source_sha256'] and parent['phase_resource_route'] == route
            and parent['peak_process_RSS_bytes'] <= 56 * 2**30 and parent['Docker_memory_cap_bytes'] == 8 * 2**30
            and 0 < parent['complete_parent_wall_seconds'] <= 1200, 'Actual parent/resource/one-attempt scope differs')
    paths = sorted(directory.glob('attempt*/e2b-episode.json'))
    require(paths == [directory/'attempt0/e2b-episode.json'], 'Only original attempt0 may qualify this readout')
    record = read(paths[0]); geometry = group.geometry(record, 0, runtime['identity'], runtime['cycle_id'])
    step = transport.step_budget(record, runtime)
    reset = read(paths[0].with_name('environment-reset.json'))
    require(reset['schema'] == 'published_fast_import_snapshot_reset_v2' and reset['base_commit'] == reset_source.BASE
            and reset['snapshot_head'] == reset_source.HEAD and reset['snapshot_tree'] == reset['upstream_tree'] == reset_source.TREE
            and reset['upstream_commit_source'] == {'path': str(reset_source.UPSTREAM), 'sha256': reset_source.UPSTREAM_SHA}
            and reset['fresh_index_worktree_clean'] is True
            and record['direct_source_sha256'].get(str(reset_source.UPSTREAM)) == reset_source.UPSTREAM_SHA
            and record['direct_source_sha256'].get(str(Path(reset_source.__file__))) == sha(reset_source.__file__), 'Original task29 reset/tree/source differs')
    image_receipt = image.qualified_evidence(record)
    require(sha(admission.CORE) == admission.CORE_SHA, 'Original actual-q core source changed')
    core = admission.load(admission.CORE, '_TRAIN29_attempt0_original_density_core')
    # Reuse the original semantic helper verbatim except its explicit source-cost scope.
    episode_code = inspect.getsource(original.episode)
    episode_before = "for path, digest in record['direct_source_sha256'].items(): require(sha(path) == digest, 'Actual episode source changed: '+path)"
    episode_after = 'direct_sources(record, packet)'
    episode_changed = guard.substitute(episode_code, [(episode_before, episode_after)])
    scope = {**vars(original), 'sha': sha, 'read': read, 'direct_sources': direct_sources}
    exec(compile(episode_changed, __file__+':original-episode-source-cost-only', 'exec'), scope)
    observation = scope['episode'](record, runtime, core)
    actual_guard = guard.prepared()
    calls = []
    for call in record['density_calls']:
        actual = actual_guard(call)
        projected = {**call, 'committed_observer_sha256': transport.OBSERVER_SHA}
        committed = transport.committed(projected, runtime['identity'])
        calls.append({**committed, **actual})
    require(sum(c['committed_actions'] for c in calls) == geometry['actions'] == observation['action_tokens'], 'Graph/committed/q action coverage differs')
    coverage = summary.summary_coverage(directory)
    expected_row = {k: geometry[k] for k in ('attempt_index', 'seed', 'rollout_id', 'reset_id', 'reward', 'calls', 'actions', 'maximum_full_tokens')}
    collected = parent['cycle']
    require(collected['schema'] == 'e2b_TRAIN29_actual_attempt0_diagnostic_collection_v1'
            and collected['new_reset_attempts'] == [expected_row] and collected['rewards'] == [geometry['reward']]
            and collected['new_tool_attempts'] == 1 and collected['population_reward_variance'] is None
            and collected['genuine_variance_observed'] is None and collected['original_zero_variance_skip_required'] is None
            and collected['learner_or_export_or_reload_or_restore_called'] is False, 'Original one-attempt result differs')
    stopped = {r['pid'] for r in parent['stopped_owned_processes']}
    final = parent['final_resource_snapshot']
    require(parent['cleanup_errors'] == [] and not any(o['pid'] in stopped for i in range(6) for o in final['gpus'][str(i)]['owners'])
            and final['active_lab_jobs'] == [] and parent['owned_container_closures']
            and all(c.get('already_absent') is True for c in parent['owned_container_closures']), 'Owned cleanup evidence incomplete')
    # Containers are checked against retained intent receipts; no live Docker action.
    for c in parent['owned_container_closures']:
        require(Path(c['intent']).parent == directory/'containers0' and Path(c['intent']).exists(), 'Owned container closure lacks intent')
    energy = parent['board_energy']
    require(energy['gpu_uuids'] == [resources.UUID0] and energy['complete_parent_energy'] is None, 'Board scope changed')
    proof = {'original_episode_helper': ref(original.__file__), 'episode_seams': [[episode_before, episode_after]],
        'original_role_helper': ref(transport.__file__), 'role_seams': [[before, after]],
        'prompt_tail_guard': ref(guard.__file__), 'all_original_semantics_preserved': True,
        'source_scope_cost_seam_explicit': True, 'full_archive_or_model_rehash_claimed': False}
    return {'schema': 'e2b_TRAIN29_original_attempt0_independent_readout_v1', 'status': 'ORIGINAL_ATTEMPT0_REAL_Q_GRADER_CLEANUP_QUALIFIED',
        'refreshed_at_UTC': datetime.now(timezone.utc).isoformat(), 'operation': {'job': str(JOB), 'admitted_plan': ref(PLAN), 'manifest': ref(MANIFEST), 'receipt': ref(JOB/'receipt.json')},
        'cost_prespec': ref(PRESPEC), 'task_number': 29, 'instance_id': group.TASK, 'cycle_id': runtime['cycle_id'],
        'record': ref(paths[0]), 'geometry': geometry, 'common_policy': group.policy(runtime['identity']), 'actual_actor_identity': runtime['identity'],
        'observation': observation, 'step_budget': step, 'graph_committed_calls': calls, 'summary_coverage': coverage,
        'reset': reset, 'original_image_receipt': image_receipt, 'graphics_epoch_binding': graphics, 'CPU_roles': roles,
        'source_scope': SOURCE_SCOPE, 'helper_source_inverse': proof, 'strict_grader': {'receipt': ref(paths[0].with_name('grader-result.json')),
            'actual_result': record['verification'], 'normal_original_pytest_failure': True, 'source_bound_original_grader': True},
        'owned_cleanup_verified': True, 'cleanup_proof_scope': 'Retained original start/session/role/GPU final-owner and already-absent owned-container assertions. No new live process or Docker query.',
        'queue_wall_seconds': receipt['wall_seconds'], 'parent_wall_seconds': parent['complete_parent_wall_seconds'],
        'collector_wall_seconds': next(p['wall_seconds'] for p in energy['phases'] if p['phase'] == 'collector0'),
        'measured_runtime_board_energy': energy['measured_runtime_cycle_energy'], 'complete_parent_energy': None,
        'training_loop_throughput': None, 'useful_MFU': None, 'learner8192_guard_unchanged': True,
        'attempt0_exceeds_learner8192': geometry['maximum_full_tokens'] > 8192,
        'qualified_indices': [0], 'pending_indices': [1, 2, 3, 4, 5], 'pending_seeds': group.SEEDS[1:],
        'all6_qualified': False, 'population_reward_variance': None, 'genuine_variance_observed': None,
        'optimizer_updates': None, 'fresh_restore_verified': False, 'original_saved_onpolicy_status': 'FAILED_UNCHANGED',
        'numerical_qualification': False, 'pilot_training_quality_qualification': False, 'broader_quality_qualification': False,
        'complete_cycle_performance_qualified': False, 'complete_cycle_status': 'no qualified complete-cycle result yet',
        'suffix1_5_collection_readiness': 'HELD original same-policy seeds/order/reset/protocol/source-preserving continuation; root admission required. Attempt0 counted once; no learner admission.',
        'automatic_promotion': False, 'goal_complete': False}


if __name__ == '__main__':
    require(len(sys.argv) == 2 and sys.argv[1] == '--run', 'Default off; explicit delegated CPU readout required')
    require(sorted(os.sched_getaffinity(0)) == [45] and not OUTPUT.exists(), 'CPU45/fresh output required')
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Attempt0 reader90s')))
    signal.alarm(90)
    try:
        result = assess()
    except Exception as exc:
        result = {'schema': 'e2b_TRAIN29_original_attempt0_independent_readout_v1', 'status': 'FIRST_INDEPENDENT_FAILURE_RETAINED',
            'first_error': f'{type(exc).__name__}: {exc}', 'cost_prespec': ref(PRESPEC), 'qualified_indices': [],
            'source_scope': SOURCE_SCOPE, 'all6_qualified': False, 'optimizer_updates': None, 'automatic_promotion': False}
    result['CPU'] = {'seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'framework_modules': [n for n in sys.modules if n.split('.')[0] in ('torch', 'vllm', 'numpy', 'pynvml')],
        'GPU_HTTP_Docker_calls': 0, 'reader_source': ref(__file__)}
    require(not result['CPU']['framework_modules'] and result['CPU']['seconds'] <= 90 and result['CPU']['peak_RSS_bytes'] <= 2*2**30,
            'CPU/framework resource budget exceeded')
    with OUTPUT.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    print(json.dumps({'result': ref(OUTPUT), 'status': result['status'], 'first_error': result.get('first_error'), 'CPU': result['CPU']}))
