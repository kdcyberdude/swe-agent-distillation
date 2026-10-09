"""Default-off original same-policy multi-epoch TRAIN20 suffix2..5; no learner."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import sys
import time
import types

import e2b_next_TRAIN20_collector_resume_20261008_v2 as original
import e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1 as target_exit
from e2b_next_TRAIN20_group_resume_20261008_v2 import task_gate, geometry, policy, require, sha, TASK, PRESPEC, PRESPEC_SHA
from e2b_next_TRAIN20_suffix_group_resume_20261008_v1 import PREFIX, PENDING, load_prefix

HERE = Path(__file__).resolve().parent
ORIGINAL_SHA = '82726c4f544553f3e0c3223289347462caa69ac0b9f010371ed2a13d833384ea'
TARGET_EXIT_SHA = '86269db3d8b1ebc547805ec6c87399242101d3f7bb3a201b4e844a7c8fcfc885'


def collectors(*, collect_attempt, identity, cycle_id, learn_export, actor_reload, fresh_learner_reload):
    prefix = load_prefix()
    require(cycle_id == prefix['logical_cycle_id'] and policy(identity) == prefix['common_policy']
        and identity['actor_worker_pid'] not in {e['actor_identity']['actor_worker_pid'] for e in prefix['epochs']},
        'Suffix requires unchanged initial policy and a new actual actor owner')
    summaries = []
    for index in PENDING:
        record = collect_attempt(index, identity, cycle_id)
        summaries.append(geometry(record, index, identity, cycle_id))
    all_rows = prefix['records'] + summaries
    require(len({r['reset_id'] for r in all_rows}) == len({r['rollout_id'] for r in all_rows}) == 6,
        'Every original reset/rollout must occur once across both actual epochs')
    return {'schema': 'e2b_TRAIN20_suffix_original_actual_epoch_v1', 'task_id': TASK,
        'actor_identity': identity, 'logical_cycle_id': cycle_id, 'completed_indices_this_epoch': PENDING,
        'all4_new_reset_attempts': summaries, 'new_tool_attempts': 4,
        'earned_prefix': {'path': str(PREFIX), 'sha256': sha(PREFIX)},
        'rewards_this_epoch': [r['reward'] for r in summaries],
        'actual_new_calls': sum(r['calls'] for r in summaries), 'actual_new_actions': sum(r['actions'] for r in summaries),
        'optimizer_steps': None, 'learner_or_export_or_reload_or_restore_called': False,
        'full_K6_requires_independent_multi_epoch_readout': True, 'fullcycle_or_update_or_quality_qualified': False}


def parent_value(value):
    return {**value, 'collector_only_schema': 'e2b_TRAIN20_suffix_original_parent_v1',
        'task_id': TASK, 'collector_only': True, 'planned_new_indices': PENDING,
        'earned_prefix': {'path': str(PREFIX), 'sha256': sha(PREFIX)},
        'old_attempts_reused': True, 'old_attempts_recollected': False,
        'one_actor_epoch_expected_for_all6': False, 'explicit_original_multi_epoch_resume': True,
        'prespec': {'path': str(PRESPEC), 'sha256': PRESPEC_SHA},
        'fullcycle_or_update_or_quality_qualified': False, 'inherited_fullcycle_metadata_is_lineage_only': True}


def prepared():
    require(sha(original.__file__) == ORIGINAL_SHA and sha(target_exit.__file__) == TARGET_EXIT_SHA,
        'Qualified TRAIN20 collector/target-exit guard changed')
    runtime = original.prepared().prepared()
    namespace = runtime.main.__globals__
    namespace['__file__'] = str(Path(__file__).resolve())
    # Keep the actual five-core phase-specific thread callback; replace only role admission.
    require(runtime.Parent.gate.__globals__ is namespace and '_resume_check_thread' in namespace,
        'Original private phase/thread namespace changed')
    namespace['_resume_bind_roles'] = target_exit.bind_roles
    previous_core = namespace['learner'].core
    def core():
        api = previous_core(); result = types.SimpleNamespace(**vars(api)); result.full_cycle = collectors; return result
    namespace['learner'].core = core
    old_writer = namespace['_offpolicy_parent_write']
    require(old_writer.__code__.co_freevars == ('previous',)
        and old_writer.__code__.co_consts.count('e2b_next_TRAIN_resident_actor_parent_v1') == 1,
        'Exact full-six-only metadata wrapper changed')
    previous_writer = old_writer.__closure__[0].cell_contents
    def writer(path, value):
        previous_writer(path, parent_value(value))
    namespace['_offpolicy_parent_write'] = writer
    runtime.suffix_collectors = collectors
    return runtime


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def admission(plan, packet):
    require(plan['schema'] == 'e2b_TRAIN20_suffix_original_preparation_v1'
        and plan['dispatch_admitted'] is True and plan['default_off'] is False
        and plan['worker_sha256'] == sha(__file__) and plan['pending_indices'] == PENDING
        and plan['planned_indices'] == PENDING and plan['collector_only'] is True
        and plan['explicit_original_multi_epoch_resume'] is True
        and plan['all6_new_actual_epoch_required'] is False and plan['no_prior_records_as_new_group'] is False
        and plan['optimizer_or_fullcycle_or_quality_admitted'] is False
        and plan['earned_prefix'] == {'path': str(PREFIX), 'sha256': sha(PREFIX)},
        'Explicit pinned original multi-epoch suffix admission required')
    task_gate(packet)
    require(plan['summary_input_protocol'] == packet['summary_input_protocol'] == original.image.projection.CONTRACT
        and plan['Docker_image_alias_contract'] == packet['Docker_image_alias_contract'] == original.image.CONTRACT
        and 'agent_syntax_grade_contract' not in packet, 'Original summary/image/grader contract changed')
    prefix = load_prefix()
    require(packet['cycle_id'] == prefix['logical_cycle_id'] and policy(packet['identity']) == prefix['common_policy'],
        'Original cycle/initial-policy checkpoint differs')
    for path in (Path(__file__), Path(target_exit.__file__), Path(original.__file__),
            Path(original.image.__file__), original.image.IDENTITY, Path(original.image.projection.__file__),
            *original.image.projection.HELPERS):
        require(packet['source_sha256'].get(str(path)) == sha(path), 'Actual suffix/summary/image executable source missing')
    original.image.image_gate()


def main():
    if '--collector' in sys.argv[1:]:
        original.prepared().main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","GPU_HTTP_Docker_framework_calls":0}'); return
    require(args.plan and args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 5,
        'Fresh pinned suffix output/exact fiveCPU required')
    plan = json.loads(args.plan.read_text())
    for path, digest in plan['source_sha256'].items(): require(sha(path) == digest, 'Pinned suffix source changed:' + path)
    packet = copy.deepcopy(plan['packet']); admission(plan, packet)
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    require(packet['phase_resource_policy'] == resources.POLICY, 'Original five-core phase resource policy changed')
    route = resources.route(os.sched_getaffinity(0))
    packet.update(source_sha256=plan['source_sha256'], phase_resource_route=route, gpus=[0],
        server_cores=route['actor'], learner_cores=route['learner'], collector_cores=route['collector'])
    args.output.mkdir(); write(args.output/'executed-plan.json', plan); write(args.output/'prepared-packet.json', packet)
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original suffix controller1290s')))
    signal.setitimer(signal.ITIMER_REAL, 1290)
    record = {'schema': 'e2b_TRAIN20_suffix_original_controller_v1', 'status': 'SUFFIX_FAILURE_RETAINED',
        'worker_sha256': sha(__file__), 'plan_sha256': sha(args.plan), 'pending_indices': PENDING,
        'task_id': TASK, 'learner_or_optimizer_admitted': False,
        'allocated_cores': sorted(os.sched_getaffinity(0)), 'actual_phase_resource_route': route,
        'collector_only': True, 'learner_ceiling_modified': False, 'full_K6_or_update_qualified': False,
        'automatic_promotion': False}
    try:
        runtime = prepared(); parent = runtime.Parent(packet, args.output/'cycle')
        record['collector_only_returned'] = parent.run()
        if record['collector_only_returned']: record['status'] = 'ORIGINAL_SUFFIX2_TO5_COLLECTOR_RETURNED'
    except BaseException as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        record['controller_wall_seconds'] = time.monotonic() - began
        write(args.output/'pending-collectors-controller.json', record); signal.setitimer(signal.ITIMER_REAL, 0)
    raise SystemExit(0 if record.get('collector_only_returned') else 1)


if __name__ == '__main__':
    main()
