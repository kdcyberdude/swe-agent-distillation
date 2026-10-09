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
LEARNER = HERE / 'e2b_decode_graph_cycle_learner_resume_20261008.py'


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
    require(sha(SOURCE) == SOURCE_SHA, 'Frozen original eight-request cycle changed')
    import e2b_decode_graph_cycle_admission_resume_20261008 as graph
    graph.install()
    import e2b_offpolicy_parent_eight_request_resume_20261008 as original
    runtime = original.prepared()
    globals_ = runtime.main.__globals__
    original_admission = runtime.admission
    original_learner_phase = runtime.Parent._learner_phase

    def admission(packet):
        report = original_admission(graph.normalized(packet))
        require(packet['graph_cycle_binding'] == graph.binding(), 'Actual production graph binding differs')
        return {**report, 'graph_actor_qualification': packet['graph_actor_qualification'],
                'execution_recipe_projection': 'Original eager recipe validates unchanged model/head/sampler only; actual graph launch is independently qualified and recorded.'}

    def head_gate(fields, sources):
        from e2b_decode_graph_actor_worker_v2_resume_20261008 import check_head
        check_head(fields, 'graph')
        require(fields['graph_cycle_binding'] == graph.binding()
                and sources[fields['graph_cycle_binding']['module']] == graph.binding()['module_sha256']
                and fields['CUDA_VISIBLE_DEVICES'] == globals_['UUIDS'][0]
                and fields['base_model_path'] == str(ROOT / 'models/gemma-4-E2B-it')
                and sources[fields['processor_source']] == fields['processor_source_sha256'],
                'Actual graph worker/head/native processor source differs')
        return fields

    # Only the actual startup head gate changes. Retained eager admission still
    # executes the original full head gate, without relabeling its eager field.
    body_source = HERE / 'e2b_full_cycle_parent_v3.py'
    require(sha(body_source) == 'b4db74fa8cad8342f3b8dbcfb6d97c2fbde45ad4de9c9d0f4e01428825db9822',
            'Original actor startup lifecycle source changed')
    raw = body_source.read_text()
    class_node = next(node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef) and node.name == 'Parent')
    method_node = next(node for node in class_node.body if isinstance(node, ast.FunctionDef) and node.name == 'start_actor')
    code = ast.get_source_segment(raw, method_node)
    before = "head_gate(realized, self.packet['source_sha256'])"
    require(code.count(before) == 1, 'Unique actual actor head gate seam changed')
    globals_['_graph_actual_head_gate'] = head_gate
    namespace = dict(globals_)
    import textwrap
    exec(compile(textwrap.dedent(code.replace(before, "_graph_actual_head_gate(realized, self.packet['source_sha256'])")),
                 __file__ + ':actual-graph-head', 'exec'), namespace)
    runtime.Parent.start_actor = namespace['start_actor']
    writer_source = HERE / 'e2b_offpolicy_parent_v1.py'
    require(sha(writer_source) == json.loads((HERE / 'e2b-grpo-eight-request-resume-20261008-packet-v1.json').read_text())['source_sha256'][str(writer_source)],
            'Original offpolicy report source changed')
    writer_raw = writer_source.read_text()
    writer_node = next(node for node in ast.parse(writer_raw).body if isinstance(node, ast.FunctionDef) and node.name == 'parent_write')
    writer_code = ast.get_source_segment(writer_raw, writer_node)
    before_order = 'original: actor resident during learner update/export; fresh actor reload then fresh Adam/RNG restore'
    after_order = 'actor closes before learner update/export; fresh actor reload/resident proof then actor closes before fresh Adam/RNG restore'
    require(writer_code.count(before_order) == 1, 'Unique old lifecycle metadata seam changed')
    writer_namespace = dict(globals_['_offpolicy_parent_write'].__globals__)
    exec(compile(writer_code.replace(before_order, after_order), __file__ + ':declared-actor-closure-order', 'exec'), writer_namespace)
    original_writer = writer_namespace['parent_write']

    def learner_phase(self, phase, export=None):
        require(phase in ('update', 'restore'), 'Original learner phase differs')
        if self.actor is not None:
            actor = self.actor
            known = {pid: row for pid, row in globals_['owner'].tree(os.getpid()).items()
                     if self.pid_roles.get((pid, row['ticks'])) == self.roles[actor.pid]}
            with self.energy_phase('actor_close_before_' + phase):
                began = time.monotonic()
                globals_['stop_process'](actor, known)
                self.gate()
                snapshot = globals_['owner'].sample(globals_['owner'].LAB)
                require(actor.poll() is not None and not any(row['pid'] in known
                        for row in snapshot['gpus'][0]['owners']),
                        'Owned actor must close before learner model construction')
                self.phases.append({'phase': 'actor_close_before_' + phase,
                    'seconds': time.monotonic() - began, 'actor_pid': actor.pid,
                    'actor_exit_code': actor.returncode, 'known_owned_pids': sorted(known),
                    'GPU0_owned_actor_absent': True, 'no_model_overlap': True})
                self.actor = None
        require(self.actor is None, 'Actor remains resident before learner phase')
        return original_learner_phase(self, phase, export)

    def writer(path, result):
        result = {**result, 'graph_cycle_binding': graph.binding(),
                  'graph_actor_qualification': {'path': str(graph.GRAPH_PROOF), 'sha256': graph.GRAPH_PROOF_SHA},
                  'graph_cycle_lifecycle': 'Original collect/update/export/actor-reload/fresh-Adam-RNG-restore; owned actor closes before update and before restore.',
                  'graph_cycle_arithmetic_changes': False, 'whole_cycle_speed_qualified': False}
        original_writer(path, result)

    runtime.Parent._learner_phase = learner_phase
    runtime.admission = globals_['admission'] = admission
    globals_.update(LEARNER=LEARNER, __file__=str(Path(__file__).resolve()),
                    _offpolicy_parent_write=writer)
    return runtime


def main():
    # The untouched original collector CLI is invoked only by our owned parent
    # and inherits all GPU leases/source/role admission. It has no --run flag.
    if '--collector' in sys.argv[1:]:
        prepared().main()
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
            and plan['schema'] == 'e2b_decode_graph_fullcycle_plan_v1', 'Root graph-cycle admission required')
    require(plan['worker_sha256'] == sha(__file__) and len(os.sched_getaffinity(0)) == 14,
            'Pinned worker/exact fourteen inherited CPU cores required')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Pinned graph-cycle source changed: ' + path)
    args.output.mkdir()
    write(args.output / 'executed-plan.json', plan)
    packet = copy.deepcopy(plan['packet'])
    packet['source_sha256'] = plan['source_sha256']
    write(args.output / 'prepared-packet.json', packet)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Graph fullcycle controller1290s deadline')))
    signal.alarm(1290)
    began = time.monotonic()
    record = {'schema': 'e2b_graph_fullcycle_controller_v1', 'status': 'starting',
              'worker_sha256': sha(__file__), 'plan_sha256': sha(args.plan),
              'allocated_cores': sorted(os.sched_getaffinity(0)),
              'original_parent_seconds': 1200, 'controller_seconds': 1290,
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
