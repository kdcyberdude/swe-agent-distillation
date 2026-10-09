"""Default-off original K6/eight-request GRPO cycle with qualified graph1 decode."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = HERE / 'e2b_offpolicy_parent_eight_request_resume_20261008.py'
SOURCE_SHA = 'e3e41ec9ec14b4ef67d74c73e21cdd611521db810c2d7d971e11cca2f9589093'
LEARNER = HERE / 'e2b_decode_graph_cycle_learner_v2_resume_20261008.py'


def sha(path):
    with Path(path).open('rb') as stream:
        value = hashlib.sha256()
        for data in iter(lambda: stream.read(2 ** 20), b''):
            value.update(data)
    return value.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def prepared():
    import e2b_decode_graph_cycle_worker_resume_20261008 as original
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    runtime = original.prepared()
    resources.install()
    previous = runtime.admission
    runtime = resources.parent(runtime, Path(__file__).resolve(), LEARNER)
    namespace = runtime.main.__globals__
    previous_writer = namespace['_offpolicy_parent_write']

    def admission(packet):
        actual = packet['phase_resource_route']
        resources.project(packet)
        namespace['_collector_cpuset'] = ','.join(map(str, actual['collector']))
        namespace['_actual_resource_route'] = actual
        report = previous(resources.project(packet))
        return {**report, 'actual_phase_resource_route': actual,
                'resource_projection_is_validation_only': True,
                'learner_physical_GPU': 0, 'learner_GPU_capability': [12, 0],
                'SM89_learner_numerical_evidence_inherited': False}

    def writer(path, result):
        result = {**result, 'resource_route_schema': 'e2b_graph_cycle_phase_resource_v2',
                  'phase_resource_policy': resources.POLICY,
                  'phase_resource_route': namespace['_actual_resource_route'],
                  'learner_device_changed': True, 'learner_SM89_numerical_evidence_inherited': False,
                  'learner_whole_model_numerical_qualified': False,
                  'same_card_actor_learner_simultaneously_resident': False}
        previous_writer(path, result)

    runtime.admission = namespace['admission'] = admission
    namespace['_offpolicy_parent_write'] = writer
    return runtime

def main():
    # The declared resource-forked original collector CLI is invoked only by our owned parent
    # and inherits all GPU leases/source/role admission. It has no --run flag.
    if '--collector' in sys.argv[1:]:
        runtime = prepared()
        import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
        packet_path = Path(sys.argv[sys.argv.index('--packet') + 1])
        packet = json.loads(packet_path.read_text())
        resources.project(packet)
        runtime.main.__globals__['_collector_cpuset'] = ','.join(map(str, packet['collector_cores']))
        runtime.main()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'default_off', 'GPU_calls': 0, 'services_started': 0, 'framework_imports': 0}))
        return
    require(args.plan and args.output and not args.output.exists(), 'Fresh root-admitted graph cycle output required')
    plan = json.loads(args.plan.read_text())
    require(plan['dispatch_admitted'] is True and plan['default_off'] is False
            and plan['schema'] == 'e2b_decode_graph_fullcycle_plan_v2', 'Root graph-cycle admission required')
    require(plan['worker_sha256'] == sha(__file__) and len(os.sched_getaffinity(0)) == 5,
            'Pinned worker/exact five inherited CPU cores required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned graph-cycle source changed: ' + path)
    args.output.mkdir()
    write(args.output / 'executed-plan.json', plan)
    packet = copy.deepcopy(plan['packet'])
    packet['source_sha256'] = plan['source_sha256']
    import e2b_decode_graph_cycle_resources_v2_resume_20261008 as resources
    require(packet['phase_resource_policy'] == resources.POLICY, 'Frozen actual resource policy required')
    actual_route = resources.route(os.sched_getaffinity(0))
    packet.update(phase_resource_route=actual_route, gpus=[0], server_cores=actual_route['actor'],
                  learner_cores=actual_route['learner'], collector_cores=actual_route['collector'])
    write(args.output / 'prepared-packet.json', packet)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Graph fullcycle controller1290s deadline')))
    signal.alarm(1290)
    began = time.monotonic()
    record = {'schema': 'e2b_graph_fullcycle_controller_v2', 'status': 'starting',
              'worker_sha256': sha(__file__), 'plan_sha256': sha(args.plan),
              'allocated_cores': sorted(os.sched_getaffinity(0)),
              'original_parent_seconds': 1200, 'controller_seconds': 1290,
              'actual_phase_resource_route': actual_route, 'physical_gpus': [0],
              'learner_device_changed': True, 'learner_numerical_qualified': False,
              'protocol': packet['optimization_protocol'], 'original_onpolicy_failure': 'FAILED_UNCHANGED',
              'sampling_or_objective_changes': False, 'performance_qualified': False,
              'quality_qualified': False, 'automatic_promotion': False}
    try:
        runtime = prepared()
        parent = runtime.Parent(packet, args.output / 'cycle')
        record['fullcycle_returned'] = parent.run()
        record['status'] = 'ORIGINAL_GRAPH_FULLCYCLE_RETURNED' if record['fullcycle_returned'] else 'ORIGINAL_GRAPH_FULLCYCLE_FAILURE_RETAINED'
    except BaseException as exc:
        record.update(status='GRAPH_FULLCYCLE_CONTROLLER_FAILURE_RETAINED', error=type(exc).__name__ + ': ' + str(exc))
    finally:
        record['complete_controller_wall_seconds'] = time.monotonic() - began
        write(args.output / 'graph-cycle-controller.json', record)
        signal.alarm(0)
    raise SystemExit(0 if record.get('fullcycle_returned') else 1)


if __name__ == '__main__':
    main()
