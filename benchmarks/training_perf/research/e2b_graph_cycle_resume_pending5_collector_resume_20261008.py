"""Default-off pending5 only; earned0..4 keep their exact separate actor epochs."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import sys
import time
import types

from e2b_graph_cycle_resume_epoch_group_resume_20261008 import geometry, policy, require, sha
from e2b_graph_cycle_resume_prefix5_resume_20261008 import validate_prefix

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE / 'e2b_decode_graph_cycle_worker_v2_resume_20261008.py'
ORIGINAL_SHA = 'd5d3d712d0f0f36533e32b4be1bc14c56eb0c7dbe19612fb4c42e04287310c94'
PREFIX = HERE / 'e2b-graph-cycle-resume-prefix5-resume-20261008-result-v1.json'


def prepared():
    require(sha(ORIGINAL) == ORIGINAL_SHA, 'Original executed graph route changed')
    import e2b_decode_graph_cycle_worker_v2_resume_20261008 as original
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    from e2b_offpolicy_parent_v1 import lifecycle_source
    runtime = original.prepared()
    namespace = runtime.main.__globals__
    # The collector command resolves this actual new entry; actor source stays original.
    namespace['__file__'] = str(Path(__file__).resolve())
    code = resources.extract(lifecycle_source(), '_collect', 'Parent')
    for before, after in [('str(PYTHON)', 'str(COLLECTOR_PYTHON)'),
                          ('[12, 13]', "self.packet['collector_cores']")]:
        require(code.count(before) == 1, 'Executed collector resource seam changed')
        code = code.replace(before, after)
    old = "learner.preflight(self.packet, {'actor_identity': identity, 'cycle_id': cycle_id, 'rollouts': [record]})"
    new = "_resume_geometry(record, index, identity, cycle_id)"
    require(code.count(old) == 1, 'Unique post-collection8192 learner check changed')
    namespace['_resume_geometry'] = geometry
    runtime.Parent._collect = resources.function(code.replace(old, new), namespace, 'collector-only geometry')
    run = runtime.Parent.run
    require(run.__code__.co_consts.count('full_cycle_pass') == 1,
            'Original success constant shared by status/cleanup/return changed')
    constants = tuple('collector_only_pass' if value == 'full_cycle_pass' else value for value in run.__code__.co_consts)
    replaced = types.FunctionType(run.__code__.replace(co_consts=constants), run.__globals__,
                                  run.__name__, run.__defaults__, run.__closure__)
    replaced.__kwdefaults__ = copy.copy(run.__kwdefaults__)
    runtime.Parent.run = replaced
    original_core = namespace['learner'].core

    def collectors(*, collect_attempt, identity, cycle_id, learn_export, actor_reload, fresh_learner_reload):
        prefix = validate_prefix(json.loads(PREFIX.read_text()))
        require(cycle_id == prefix['logical_cycle_id'] and policy(identity) == prefix['common_policy'],
                'New actor differs from earned initial policy/logical cycle')
        require(identity['actor_worker_pid'] not in {e['actor_identity']['actor_worker_pid'] for e in prefix['epochs']},
                'New process epoch cannot impersonate the archived actor')
        rows = []
        for index in (5,):
            record = collect_attempt(index, identity, cycle_id)
            geometry(record, index, identity, cycle_id)
            rows.append(record)
        return {'schema': 'e2b_graph_pending5_collector_actual_epoch_v1',
                'completed_indices_this_epoch': [5], 'new_tool_attempts': 1,
                'earned_prefix': {'path': str(PREFIX), 'sha256': sha(PREFIX)},
                'actor_identity': identity, 'logical_cycle_id': cycle_id,
                'rewards': [r['reward'] for r in rows],
                'actual_new_calls': sum(len(r['segments']) for r in rows),
                'actual_new_actions': sum(sum(c['output_tokens'] for c in r['request_token_counts']) for r in rows),
                'optimizer_steps': None, 'learner_or_export_or_restore_called': False,
                'full_K6_or_update_qualified': False}

    def core():
        api = original_core()
        result = types.SimpleNamespace(**vars(api))
        result.full_cycle = collectors
        return result

    namespace['learner'].core = core
    original_writer = namespace['_offpolicy_parent_write']

    def writer(path, result):
        result = {**result, 'collector_only_schema': 'e2b_graph_pending5_collector_parent_v1',
                  'collector_only': True, 'planned_new_indices': [5],
                  'actual_resume_lifecycle': 'Same-initial-policy fresh actor activation; pending collector5 only; owned actor/Docker cleanup; no learner or reload.',
                  'inherited_fullcycle_metadata_is_lineage_only': True,
                  'earned_prefix': {'path': str(PREFIX), 'sha256': sha(PREFIX)},
                  'full_K6_or_update_qualified': False,
                  'scope': 'Only pending original8-step attempt5 under a fresh same-initial-policy actor epoch. No learner, optimizer, export, reload or fresh restore. Earned0..4 remain independently bound/count once; raw4 canonical offline recovery and all original failed GPU receipts retained.'}
        original_writer(path, result)

    namespace['_offpolicy_parent_write'] = writer

    def forbidden(*args, **kwargs):
        raise ValueError('Collector-only continuation cannot launch learner/update/export/reloads')

    for method in ('learn', 'learner_phase', '_learner_phase', 'reload_actor', '_reload_actor'):
        setattr(runtime.Parent, method, forbidden)
    runtime.resume_collectors = collectors
    return runtime


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    if '--collector' in sys.argv[1:]:
        import e2b_decode_graph_cycle_worker_v2_resume_20261008 as original
        # Original resource/eight-request CLI itself is unchanged and inherited.
        original.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'default_off', 'framework_imports': 0, 'GPU_calls': 0, 'services_started': 0}))
        return
    require(args.plan and args.output and not args.output.exists(), 'Fresh admitted plan/output required')
    plan = json.loads(args.plan.read_text())
    require(plan['schema'] == 'e2b_graph_pending5_collector_plan_v1'
            and plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['worker_sha256'] == sha(__file__) and len(os.sched_getaffinity(0)) == 5,
            'Explicit pinned collector-only root admission/exact5CPU required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned continuation source changed: ' + path)
    require(plan['earned_prefix'] == {'path': str(PREFIX), 'sha256': sha(PREFIX)}
            and plan['pending_indices'] == [5], 'Earned prefix/remaining rows changed')
    prefix = validate_prefix(json.loads(PREFIX.read_text()))
    require(policy(plan['packet']['identity']) == prefix['common_policy']
            and plan['packet']['cycle_id'] == prefix['logical_cycle_id']
            and plan['packet']['learner_sequence_max'] == 8192, 'Original policy/8192 learner guard cannot change')
    args.output.mkdir()
    write(args.output / 'executed-plan.json', plan)
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    packet = copy.deepcopy(plan['packet'])
    require(packet['phase_resource_policy'] == resources.POLICY, 'Original five-core resource policy required')
    actual = resources.route(os.sched_getaffinity(0))
    packet.update(source_sha256=plan['source_sha256'], phase_resource_route=actual,
                  gpus=[0], server_cores=actual['actor'], learner_cores=actual['learner'], collector_cores=actual['collector'])
    write(args.output / 'prepared-packet.json', packet)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Original controller1290s')))
    signal.setitimer(signal.ITIMER_REAL, 1290)
    began = time.monotonic()
    record = {'schema': 'e2b_graph_pending5_collector_controller_v1',
              'status': 'COLLECTOR_ONLY_FAILURE_RETAINED', 'plan_sha256': sha(args.plan),
              'worker_sha256': sha(__file__), 'pending_indices': [5],
              'original_parent_seconds': 1200, 'controller_seconds': 1290,
              'allocated_cores': sorted(os.sched_getaffinity(0)), 'actual_phase_resource_route': actual,
              'collector_only': True, 'learner_ceiling_modified': False,
              'full_K6_or_update_qualified': False, 'automatic_promotion': False}
    try:
        runtime = prepared()
        parent = runtime.Parent(packet, args.output / 'cycle')
        record['collector_only_returned'] = parent.run()
        if record['collector_only_returned']:
            record['status'] = 'PENDING5_COLLECTOR_ONLY_RETURNED'
    except BaseException as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        record['controller_wall_seconds'] = time.monotonic() - began
        write(args.output / 'pending-collectors-controller.json', record)
        signal.setitimer(signal.ITIMER_REAL, 0)
    raise SystemExit(0 if record.get('collector_only_returned') else 1)


if __name__ == '__main__':
    main()
