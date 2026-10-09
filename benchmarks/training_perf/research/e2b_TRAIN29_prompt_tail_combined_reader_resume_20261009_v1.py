"""Held streaming readout: earned original attempt0 plus actual suffix1-5."""
import argparse
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from datetime import datetime, timezone

import e2b_TRAIN29_attempt0_independent_readout_resume_20261009_v1 as helpers
import e2b_TRAIN29_prompt_tail_suffix1_5_parent_resume_20261009_v1 as suffix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREPARATION = HERE / 'e2b_TRAIN29_prompt_tail_combined_reader_preparation_resume_20261009_v1.json'
require, sha, read, ref = helpers.require, helpers.sha, helpers.read, helpers.ref
group, guard, original = helpers.group, helpers.guard, helpers.original
transport, graph, resources = helpers.transport, helpers.graph, helpers.resources


def exact_operation(plan):
    op = plan['operation']
    require(op is not None, 'Exact closed suffix operation must be bound')
    job = Path(op['job'])
    for name in ('admitted_plan', 'manifest', 'root_review'):
        require(sha(op[name]['path']) == op[name]['sha256'], 'Actual root suffix metadata changed: ' + name)
    actual, manifest, launch, receipt = [read(p) for p in (op['admitted_plan']['path'], job/'job.json', job/'launch.json', job/'receipt.json')]
    require(manifest == read(op['manifest']['path']) and sha(job/'job.json') == launch['job_sha256'] == op['manifest']['sha256']
        and manifest['label'] == receipt['label'] == job.name == plan['expected_job_label']
        and actual['root_source_admission'] == {k: op['root_review'][k] for k in ('path', 'sha256')}, 'Suffix exact queue/root contract differs')
    suffix.root_admission(actual)  # Pure original held-contract/source/prefix admission; no runtime factory.
    require(manifest['source_sha256'] == launch['source_sha256'] == {**actual['source_sha256'], op['admitted_plan']['path']: op['admitted_plan']['sha256']}
        and launch['command'] == receipt['command'] == [a.replace('{output}', str(job/'worker')) for a in manifest['command']]
        and receipt['reason'] == 'completed' and receipt['exit_code'] in (0, 1) and receipt['timed_out'] is False
        and not receipt.get('resource_violation') and 0 < receipt['wall_seconds'] <= 1320,
        'Suffix actual source/argv/terminal receipt differs')
    require(manifest['gpus'] == launch['gpus'] == receipt['gpus'] == [0] and launch['uuids'] == [resources.UUID0]
        and manifest['cpu_threads'] == 5 and manifest['worker_threads'] == 2 and manifest['max_ram_gib'] == 64
        and manifest['max_gpu_memory_mib'] == {'0': 30000} and manifest['timeout_seconds'] == 1320
        and manifest['diagnostic_timing'] is True and manifest['dispatch_allowed'] is True
        and manifest['environment'] == {}, 'Original suffix allocation/caps/scope differs')
    require(read(job/'worker/executed-plan.json') == actual, 'Actual executed suffix plan differs')
    return job, actual, manifest, launch, receipt


def verify_small_inventory(job, manifest):
    verified, inherited, total = [], [], 0
    suffixes = {'.py', '.json', '.md', '.txt', '.toml', '.cfg', '.ini', '.sh', '.yaml', '.yml'}
    for path, digest in manifest['source_sha256'].items():
        p = Path(path); archived = job/'sources'/digest
        require(archived.exists() and archived.stat().st_size == p.stat().st_size, 'Actual retained source size missing')
        row = {'path': path, 'sha256': digest, 'bytes': p.stat().st_size}
        if p.suffix in suffixes and p.stat().st_size <= 8*2**20:
            total += p.stat().st_size*2
            require(total <= 128*2**20 and sha(p) == sha(archived) == digest, 'Actual small live/archive source differs')
            verified.append(row)
        else:
            inherited.append({**row, 'independently_rehashed': False})
    return {'verified_small_sources': verified, 'inherited_large_or_binary_source_identities': inherited,
        'model_archive_reference_payloads_read': False, 'source_hash_budget_bytes': total}


def original_role_readout(directory, launch, route):
    code = helpers.function(transport.__file__, 'roles')
    before = "list(range(8)) if label in ('actor0', 'actor1') else (\n                list(range(8, 12)) if label in ('update', 'restore') else [12, 13])"
    after = "_route['actor'] if label in ('actor0', 'actor1') else (_route['learner'] if label in ('update', 'restore') else _route['collector'])"
    scope = {**vars(transport), '_route': route, 'sha': sha}
    exec(compile(guard.substitute(code, [(before, after)]), __file__+':original-resource-route-only', 'exec'), scope)
    return scope['roles'](directory, launch)


def episode_helper():
    require(sha(original.__file__) == '418bd1b2cf8c1c3cd10ebd84eec799e3f5be27fb0d90a7e61df2a6345650968f', 'Original episode/q reader changed')
    code = inspect.getsource(original.episode)
    before = "for path, digest in record['direct_source_sha256'].items(): require(sha(path) == digest, 'Actual episode source changed: '+path)"
    after = 'direct_sources(record, packet)'
    scope = {**vars(original), 'sha': sha, 'read': read, 'direct_sources': helpers.direct_sources}
    exec(compile(guard.substitute(code, [(before, after)]), __file__+':same-explicit-source-cost-scope', 'exec'), scope)
    return scope['episode'], [[before, after]]


def assess(plan):
    job, actual, manifest, launch, receipt = exact_operation(plan)
    directory = job/'worker/cycle'
    inventory = verify_small_inventory(job, manifest)
    prepared, runtime, parent = [read(p) for p in (job/'worker/prepared-packet.json', directory/'runtime-packet.json', directory/'full-cycle-parent.json')]
    route = resources.route(launch['cores'])
    require(prepared == {**actual['packet'], 'source_sha256': actual['source_sha256'], 'phase_resource_route': route,
        'gpus': [0], 'server_cores': route['actor'], 'learner_cores': route['learner'], 'collector_cores': route['collector']}, 'Original suffix prepared packet differs')
    group.task_gate(prepared); group.task_gate(runtime)
    require(runtime['source_sha256'] == prepared['source_sha256']
        and {k for k in runtime['identity'] if runtime['identity'][k] != prepared['identity'].get(k)} <= {'actor_worker_pid', 'adapter_id'}
        and runtime['cycle_id'] == suffix.CYCLE_ID and runtime['graph_prompt_tail_contract'] == guard.CONTRACT,
        'Actual suffix epoch/policy/protocol differs')
    prefix = suffix.earned_prefix_policy_gate(runtime['identity'], runtime['cycle_id'])
    require(plan['qualified_prefix'] == {k: ref(suffix.PREFIX)[k] for k in ('path', 'sha256')}
        and prefix['actual_actor_identity']['actor_worker_pid'] != runtime['identity']['actor_worker_pid'],
        'Prefix must retain its separate actual actor epoch')
    graphics = transport.committed_packet(job, graph.normalized(resources.project(prepared)))
    roles = original_role_readout(directory, launch, route)
    controller = read(job/'worker/next-TRAIN-collector-controller.json')
    require(controller['schema'] == 'e2b_TRAIN29_suffix1_5_prompt_tail_controller_v1'
        and controller['planned_indices'] == list(range(1,6)) and controller['learner_or_optimizer_admitted'] is False
        and controller['automatic_promotion'] is False and controller['allocated_cores'] == launch['cores']
        and controller['plan_sha256'] == plan['operation']['admitted_plan']['sha256']
        and controller['worker_sha256'] == actual['worker_sha256'] == sha(actual['worker'])
        and 0 < controller['controller_wall_seconds'] <= 1290, 'Suffix controller source/scope/cost differs')
    require(parent['collector_only_schema'] == 'e2b_TRAIN29_suffix1_5_prompt_tail_parent_v1'
        and parent['planned_new_indices'] == list(range(1,6)) and parent['old_attempts_reused'] is False
        and parent['one_actor_epoch_expected_for_suffix1_5'] is True and parent['fullcycle_or_update_or_quality_qualified'] is False
        and parent['source_sha256'] == actual['source_sha256'] and parent['phase_resource_route'] == route
        and parent['peak_process_RSS_bytes'] <= 56*2**30 and parent['Docker_memory_cap_bytes'] == 8*2**30
        and 0 < parent['complete_parent_wall_seconds'] <= 1200, 'Suffix original parent/resource contract differs')
    require(sha(helpers.admission.CORE) == helpers.admission.CORE_SHA, 'Original actual-q core changed')
    core = helpers.admission.load(helpers.admission.CORE, '_TRAIN29_suffix_original_density_core')
    verify_episode, seams = episode_helper(); actual_guard = guard.prepared()
    paths = sorted(directory.glob('attempt*/e2b-episode.json'))
    expected_indices = list(range(1, 1+len(paths)))
    require(len(paths) <= 5 and [p.parent.name for p in paths] == [f'attempt{i}' for i in expected_indices], 'Foreign/duplicate/missing nonprefix suffix records')
    rows, observations, calls, budgets = [], [], [], []
    for index, path in zip(expected_indices, paths):
        record = read(path)
        geometry = group.geometry(record, index, runtime['identity'], runtime['cycle_id'])
        reset = read(path.with_name('environment-reset.json'))
        require(reset['schema'] == 'published_fast_import_snapshot_reset_v2' and reset['base_commit'] == helpers.reset_source.BASE
            and reset['snapshot_head'] == helpers.reset_source.HEAD and reset['snapshot_tree'] == reset['upstream_tree'] == helpers.reset_source.TREE
            and reset['upstream_commit_source'] == {'path': str(helpers.reset_source.UPSTREAM), 'sha256': helpers.reset_source.UPSTREAM_SHA}
            and reset['fresh_index_worktree_clean'] is True
            and record['direct_source_sha256'].get(str(helpers.reset_source.UPSTREAM)) == helpers.reset_source.UPSTREAM_SHA
            and record['direct_source_sha256'].get(str(Path(helpers.reset_source.__file__))) == sha(helpers.reset_source.__file__), 'Original suffix reset/tree/source differs')
        helpers.image.qualified_evidence(record)
        budgets.append(transport.step_budget(record, runtime))
        observed = verify_episode(record, runtime, core)
        for call in record['density_calls']:
            graph_row = actual_guard(call)
            committed = transport.committed({**call, 'committed_observer_sha256': transport.OBSERVER_SHA}, runtime['identity'])
            calls.append({'attempt_index': index, **committed, **graph_row})
        require(sum(c['committed_actions'] for c in calls if c['attempt_index'] == index) == geometry['actions'] == observed['action_tokens'], 'Every suffix action must bind original q and actual graph')
        rows.append({**geometry, 'record': ref(path), 'actual_actor_identity': runtime['identity'], 'epoch_authority': ref(job/'receipt.json')})
        observations.append(observed)
        del record
    stopped = {r['pid'] for r in parent['stopped_owned_processes']}; final = parent['final_resource_snapshot']
    require(parent['cleanup_errors'] == [] and not any(o['pid'] in stopped for i in range(6) for o in final['gpus'][str(i)]['owners'])
        and final['active_lab_jobs'] == [] and parent['owned_container_closures']
        and all(c.get('already_absent') is True for c in parent['owned_container_closures']), 'Suffix owned cleanup incomplete')
    for c in parent['owned_container_closures']:
        require(Path(c['intent']).parent == directory/'containers0' and Path(c['intent']).exists(), 'Owned suffix closure lacks intent')
    coverage = helpers.summary.summary_coverage(directory)
    complete = parent['status'] == 'collector_only_pass'
    if complete:
        require(receipt['exit_code'] == 0 and controller['status'] == 'ORIGINAL_SUFFIX1_5_RETURNED'
            and controller['collection_returned'] is True and roles['labels'] == ['actor0', *[f'collector{i}' for i in range(1,6)]]
            and expected_indices == list(range(1,6)) and not (directory/'cpu-partition-rejection.json').exists(), 'Complete suffix requires all five genuine closed records')
        collected = parent['cycle']; simple = [{k:r[k] for k in ('attempt_index','seed','rollout_id','reset_id','reward','calls','actions','maximum_full_tokens')} for r in rows]
        require(collected['schema'] == 'e2b_TRAIN29_actual_suffix1_5_collection_v1' and collected['new_reset_attempts'] == simple
            and collected['rewards'] == [r['reward'] for r in rows] and collected['new_tool_attempts'] == 5
            and collected['earned_attempt0'] == {'path': str(suffix.PREFIX), 'sha256': suffix.PREFIX_SHA}
            and collected['earned_attempt0_counted_once_and_not_recollected'] is True
            and collected['population_reward_variance'] is None and collected['genuine_variance_observed'] is None
            and collected['original_zero_variance_skip_required'] is None
            and collected['learner_or_export_or_reload_or_restore_called'] is False, 'Suffix group cannot invent K6 variance or learner')
    combined = [{**prefix['geometry'], 'record': prefix['record'], 'actual_actor_identity': prefix['actual_actor_identity'],
        'epoch_authority': {'path': str(suffix.PREFIX), 'sha256': suffix.PREFIX_SHA}}, *rows]
    require([r['attempt_index'] for r in combined] == list(range(len(combined))) and len(combined) <= 6
        and len({r['seed'] for r in combined}) == len({r['reset_id'] for r in combined}) == len({r['rollout_id'] for r in combined}) == len(combined)
        and all(group.policy(r['actual_actor_identity']) == prefix['common_policy'] for r in combined), 'Original combined group duplication/common-policy failure')
    rewards = [r['reward'] for r in combined]
    variance = sum((r-sum(rewards)/6)**2 for r in rewards)/6 if complete and len(combined) == 6 else None
    oversized = [{'attempt_index': r['attempt_index'], 'maximum_full_tokens': r['maximum_full_tokens']} for r in combined if r['maximum_full_tokens'] > 8192]
    return {'schema': 'e2b_TRAIN29_original_combined_epoch_independent_readout_v1',
        'status': 'SIX_GENUINE_ORIGINAL_TRAIN29_ATTEMPTS_SEPARATE_EPOCHS_QUALIFIED' if variance is not None else 'PARTIAL_ORIGINAL_TRAIN29_SUFFIX_FAILURE_RETAINED',
        'refreshed_at_UTC': datetime.now(timezone.utc).isoformat(), 'operation': plan['operation'], 'qualified_prefix': plan['qualified_prefix'],
        'task_number': 29, 'instance_id': group.TASK, 'cycle_id': suffix.CYCLE_ID, 'common_initial_policy': prefix['common_policy'],
        'records': combined, 'qualified_indices': [r['attempt_index'] for r in combined], 'pending_indices': list(range(len(combined),6)),
        'all6_qualified': variance is not None, 'actual_rewards': rewards, 'population_reward_variance': variance,
        'original_zero_variance_skip_required': variance == 0 if variance is not None else None,
        'genuine_variance_observed': variance > 0 if variance is not None else None,
        'suffix_observations': observations, 'graph_committed_calls': calls, 'eight_step_receipts': budgets, 'summary_coverage': coverage,
        'actual_epoch_identities': [prefix['actual_actor_identity'], runtime['identity']], 'CPU_roles': roles,
        'graphics_epoch_binding': graphics, 'source_scope': inventory, 'original_episode_source_cost_seams': seams,
        'owned_cleanup_verified': True, 'cleanup_scope': 'Earned prefix authority plus retained original suffix role/start/session/final-GPU-owner and absent-container assertions; no live service query.',
        'queue_receipt': receipt, 'parent_status': parent['status'], 'parent_error': parent.get('error'),
        'learner8192_guard_unchanged': True, 'oversized_original_records': oversized, 'learner_admission_blocked': bool(oversized),
        'optimizer_updates': None, 'learner_or_reload_or_restore_qualified': False, 'original_saved_onpolicy_status': 'FAILED_UNCHANGED',
        'numerical_qualification': False, 'pilot_training_quality_qualification': False, 'broader_quality_qualification': False,
        'complete_cycle_performance_qualified': False, 'complete_cycle_status': 'no qualified complete-cycle result yet',
        'time_to_equivalent_quality': None, 'useful_MFU': None, 'automatic_promotion': False, 'goal_complete': False}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--run', action='store_true'); p.add_argument('--plan', type=Path); p.add_argument('--output', type=Path); args = p.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_Docker_framework_calls":0}'); return
    require(args.plan and args.output and not args.output.exists() and sorted(os.sched_getaffinity(0)) == [45], 'Fresh root-admitted CPU45 output required')
    plan = read(args.plan); held = read(PREPARATION)
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False and plan['reader_sha256'] == sha(__file__)
        and plan['qualified_prefix'] == held['qualified_prefix'] and plan['cost_cap'] == held['cost_cap'], 'Exact bounded combined-reader admission required')
    for path, digest in plan['source_sha256'].items():
        require(Path(path).stat().st_size <= 8*2**20 and sha(path) == digest, 'Reader source/metadata dependency changed or exceeds scope')
    began = time.monotonic(); signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Combined reader180s'))); signal.alarm(180)
    try:
        result = assess(plan)
    except Exception as exc:
        result = {'schema': 'e2b_TRAIN29_original_combined_epoch_independent_readout_v1', 'status': 'FIRST_INDEPENDENT_SUFFIX_FAILURE_RETAINED',
            'first_error': f'{type(exc).__name__}: {exc}', 'operation': plan.get('operation'), 'qualified_prefix': plan['qualified_prefix'],
            'all6_qualified': False, 'optimizer_updates': None, 'automatic_promotion': False}
    result['CPU'] = {'seconds': time.monotonic()-began, 'affinity': sorted(os.sched_getaffinity(0)),
        'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, 'GPU_HTTP_Docker_calls': 0,
        'framework_modules': [n for n in sys.modules if n.split('.')[0] in ('torch','vllm','numpy','pynvml')], 'reader_source': ref(__file__)}
    require(not result['CPU']['framework_modules'] and result['CPU']['seconds'] <= 180 and result['CPU']['peak_RSS_bytes'] <= 2*2**30, 'Combined reader cost/framework cap exceeded')
    with args.output.open('x') as f: json.dump(result, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n')
    print(json.dumps({'status': result['status'], 'first_error': result.get('first_error'), 'output': ref(args.output), 'CPU': result['CPU']}))


if __name__ == '__main__':
    main()
