"""Retain earned seed5 despite its specific failed GPU2 observer finalization.

The actual outer exit1, absent counter closure and unknown GPU2 bandwidth stay
explicit. Original source, owner, rollout, CURRENT and density gates remain.
"""
import ast
import hashlib
import inspect
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-parent-readout-v7')
base = prior.base
HERE, ROOT, PARENT = prior.HERE, prior.ROOT, prior.PARENT
require, read, sha, pinned = prior.require, prior.read, prior.sha, prior.pinned
FAILURE_AUDIT = HERE / 'baseline32k-large-grpo-cycle-collection-v8-failure-audit-v1.json'
FAILURE_SHA = 'e0e0e4354435fc0f2612e2288a1d65a47186455805cbde6a7bd58d5f615c4301'


def failed_observer_gate():
    require(sha(FAILURE_AUDIT) == FAILURE_SHA, 'Exact closed source-only observer failure evidence')
    proof = read(FAILURE_AUDIT)
    require(proof['actual_parent'] == str(PARENT) and proof['queue']['exit_code'] == 1
        and proof['queue']['timed_out'] is False and proof['outer']['collection_phase_completed'] is False
        and proof['original_collector']['completed'] is True and proof['original_collector']['error'] is None
        and proof['earned_attempt']['attempt_index'] == 5 and proof['earned_attempt']['seed'] == 2026092905,
        'Only actual completed original seed5 with this separately failed observer')
    for name in ('queue_receipt', 'outer_result', 'inner_result', 'attempt5_handoff', 'projection', 'handoff_ready'):
        link = proof['evidence'][name]
        require(sha(link['path']) == link['sha256'], 'Actual closed source/receipt evidence changed: ' + name)
    require(not (PARENT / 'worker/large-counter-closure.json').exists(),
            'Retain missing counter-closure evidence; never synthesize one')
    captures = proof['counter_capture_tails']
    require(len(captures) == 6 and [row['gpu'] for row in captures] == list(range(6)),
            'Exact six actual counter tails including the failed GPU2')
    for capture in captures:
        path = PARENT / 'worker' / ('large-pm' + str(capture['gpu']) + '-0.log')
        require(str(path) == capture['path'] and path.stat().st_size == capture['file_bytes'],
                'Actual closed counter capture identity')
        with path.open('rb') as stream:
            stream.seek(capture['tail_offset'])
            tail = stream.read(capture['tail_bytes'])
        require(len(tail) == capture['tail_bytes'] and hashlib.sha256(tail).hexdigest() == capture['tail_sha256'],
                'Exact immutable counter terminal evidence')
        terminal = capture['terminal_rows'][-1]
        if capture['gpu'] == 2:
            require(terminal == dict(type='error', capture_valid=False,
                detail='Stopped object timestamp mapping changed during finalization')
                and capture['terminal_rows'][0]['type'] == 'final_timestamp_instability'
                and capture['terminal_rows'][0]['stage'] == 'before_metrics'
                and capture['terminal_rows'][0]['index'] == 0,
                'Only the observed GPU2 timestamp finalization failure remains unknown')
        else:
            require(terminal['type'] == 'summary' and terminal['status'] == 'covered_intervals_only',
                    'Every other actual capture retains its separate covered-interval summary')
    return True


source = ast.parse(inspect.getsource(base.archive_gate))
counter_test = next(node.args[0] for node in ast.walk(source) if isinstance(node, ast.Call)
    and any(isinstance(arg, ast.Constant) and arg.value ==
        'All six actual collection counters closed; this remains a collection scope' for arg in node.args))
archive_gate = prior.routed(base.archive_gate, {
    'original.supervisor.names(0)': 'original.supervisor.names(2)',
    "'-preparation-v5.json'": "'-preparation-v8.json'",
    "receipt['exit_code'] == 0": "receipt['exit_code'] == 1",
    "result['collection_phase_completed'] is True": "result['collection_phase_completed'] is False",
    "result['cleanup_errors'] == []":
        "result['cleanup_errors'] == ['Phase counter finalization failed: [{\"gpu\": 2, \"exit_code\": 1}]']",
    "read(PARENT / 'worker/large-counter-closure.json')['records']": 'None',
    ast.unparse(counter_test): 'failed_observer_gate()',
    "'All six actual collection counters closed; this remains a collection scope'":
        "'Exact observer failure preserved independently of original earned rollout gates'",
}, dict(base.archive_gate.__globals__, PARENT=PARENT, failed_observer_gate=failed_observer_gate))


def prepared(epoch):
    namespace = prior.prepared(epoch)
    namespace['archive_gate'] = archive_gate
    return namespace


admitted_path = prior.routed(base.admitted_path, {
    "'-admitted-v3.json'": "'-admitted-v8.json'",
}, dict(base.admitted_path.__globals__))
admission = prior.routed(base.admission, {
    'epoch == 0': 'epoch == 2', "'-PREP-v3.json'": "'-PREP-v8.json'",
}, dict(base.admission.__globals__, admitted_path=admitted_path))


def observer_scope():
    return dict(outer_parent_exit_code=1, outer_collection_phase_completed=False,
        failure_audit=dict(path=str(FAILURE_AUDIT), sha256=FAILURE_SHA),
        GPU2_capture_valid=False, GPU2_bandwidth=None, all6_bandwidth=None,
        original_rollout_success_distinct_from_observer_failure=True,
        original_outer_GPU_completion_promoted=False, complete_cycle_qualified=False)


def audit(spec, namespace):
    return dict(prior.audit(spec, namespace), failed_counter_observation=observer_scope())


def export_chunk(spec, namespace):
    return dict(prior.export_chunk(spec, namespace), failed_counter_observation=observer_scope())


body = base.original.prior.prior.main


def join_chunks(spec):
    return dict(body.__globals__['join_chunks'](spec), failed_counter_observation=observer_scope())


if __name__ == '__main__':
    namespace = dict(body.__globals__, prepared=prepared, admission=admission,
        audit=audit, export_chunk=export_chunk, join_chunks=join_chunks)
    main = FunctionType(body.__code__, namespace, body.__name__, body.__defaults__, body.__closure__)
    main.__kwdefaults__ = body.__kwdefaults__
    main()
