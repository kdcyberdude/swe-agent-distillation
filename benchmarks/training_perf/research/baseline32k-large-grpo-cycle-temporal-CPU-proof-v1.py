"""Bounded CPU metadata proof: original schedule, passive clocks, no framework."""
import ast
from collections import namedtuple
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    began = time.monotonic()
    path = HERE / 'baseline32k-large-grpo-cycle-resident-v2.py'
    spec = importlib.util.spec_from_file_location('passive_temporal', path)
    observer = importlib.util.module_from_spec(spec); spec.loader.exec_module(observer)
    source = (ROOT / 'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py').read_text()
    function = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef))
    Segment = namedtuple('Segment', 'input_ids action_mask old_logprobs resum_segment_index')
    globals_ = {'Segment': Segment}
    exec(compile(ast.Module(body=[function], type_ignores=[]), '<original_schedule_unchanged>', 'exec'), globals_)
    original = globals_['serialized_segment_schedule']
    rollouts = [SimpleNamespace(task_id='requests_7505', rollout_id=str(i), action_count=4,
        segments=[Segment(tuple(range(5+j)), (False,)*(3+j)+(True, True), (None,)*(3+j)+(0.,0.), j)
                  for j in range(2)]) for i in range(6)]
    advantages = {('requests_7505', str(i)): float(i-2) for i in range(6)}
    total_passes, failed_passes, reload_passes = 0, 0, 0
    for rank in range(6):
        observer._passes.clear(); observer._reload_phases.clear()
        callbacks = SimpleNamespace(completed_passes=[])
        @contextmanager
        def execution(target):
            yield
            callbacks.completed_passes.append({'original_stub_completed': True})
        callbacks.execution = execution
        observer.observe(callbacks, rank)
        def reload(policy, directory, *, rank):
            for _ in range(2):
                with callbacks.execution(policy): pass
            return 'original_reload_return'
        namespace = {'serialized_segment_schedule': original, 'old': SimpleNamespace(resum=SimpleNamespace(verify_adapter_reload=reload))}
        exec('def update(args): return args', namespace)
        observer.bind_schedule(SimpleNamespace(update=namespace['update']), enabled=True)
        schedule = namespace['serialized_segment_schedule'](rollouts, advantages, rank=rank, world_size=6)
        expected = original(rollouts, advantages, rank=rank, world_size=6)
        assert list.__len__(schedule) == len(expected) == 12
        assert all(actual == reference for actual, reference in zip(list.__iter__(schedule), expected))
        target = object()
        for phase in ('all_action_parity', 'gradient_accumulation'):
            for row in schedule:
                with callbacks.execution(target): pass
            rows = observer.snapshot()['host_resident_passes'][-12:]
            assert len(rows) == 12 and all(x['phase'] == phase for x in rows)
            assert sum(x['real_segment'] for x in rows) == 2
            assert sum(x['useful_action_tokens'] for x in rows) == 4
            assert all(x['executed_segment_tokens'] == 2 and x['useful_segment_tokens'] == 0 for x in rows if not x['real_segment'])
            assert all(x['start']['monotonic_ns'] <= x['end']['monotonic_ns'] and x['completed'] for x in rows)
            total_passes += len(rows)
        assert observer._active is None
        assert namespace['old'].resum.verify_adapter_reload(target, Path('unused'), rank=rank) == 'original_reload_return'
        assert all(x['phase'] == 'adapter_reload_check' for x in observer.snapshot()['host_resident_passes'][-2:])
        reload_passes += 2
        try:
            with callbacks.execution(target): raise LookupError('retained original failure')
        except LookupError: pass
        assert observer.snapshot()['host_resident_passes'][-1]['completed'] is False
        assert observer.snapshot()['host_resident_passes'][-1]['error_type'] == 'LookupError'
        failed_passes += 1
    # Only routes and passive metadata differ from the last held worker/controller.
    old = (HERE / 'baseline32k-large-grpo-cycle-worker-v3.py').read_text()
    new = (HERE / 'baseline32k-large-grpo-cycle-worker-v4.py').read_text()
    replacements = [
        ("PREP = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-v3.json'", "PREP = HERE / 'baseline32k-large-grpo-cycle-learner-PREP-v4.json'"),
        ("AP = HERE / 'baseline32k-large-grpo-cycle-learner-admitted-v3.json'", "AP = HERE / 'baseline32k-large-grpo-cycle-learner-admitted-v4.json'"),
        ("resident='baseline32k-large-grpo-cycle-resident-v1.py'", "resident='baseline32k-large-grpo-cycle-resident-v2.py'"),
        ('    runtime_factory = None\n', '    runtime_factory = None\n    modules = None\n    update_start = None\n'),
        ("        arguments = dict(plan['original_update'])", "        learner.update.__globals__['SOURCE_RECORD'] = HERE / 'baseline32k-large-grpo-cycle-source-record-v4.json'\n        learner.update.__globals__['ADMISSIONS'] = HERE / 'baseline32k-large-grpo-cycle-admissions-v4.json'\n        modules.resident.bind_schedule(learner, enabled=True)\n        arguments = dict(plan['original_update'])"),
        ('        learner.update(SimpleNamespace(**arguments))', '        update_start = modules.resident.anchor()\n        learner.update(SimpleNamespace(**arguments))\n        update_end = modules.resident.anchor()'),
        ('            completed_resident_passes=[] if callbacks is None else callbacks.completed_passes,', '            completed_resident_passes=[] if callbacks is None else callbacks.completed_passes,\n            passive_temporal_ledger=dict(update_start=update_start, update_end=update_end, **modules.resident.snapshot()),'),
        ('            retained_until_process_teardown=True, optimizer_or_complete_cycle_qualification=False))', '            retained_until_process_teardown=True, optimizer_or_complete_cycle_qualification=False,\n            passive_temporal_ledger=None if modules is None else dict(update_start=update_start, failure_end=modules.resident.anchor(), **modules.resident.snapshot())))')]
    for before, after in replacements:
        assert old.count(before) == 1 and new.count(after) == 1
        new = new.replace(after, before, 1)
    assert new == old
    controller3 = (HERE / 'baseline32k-large-grpo-cycle-controller-v3.py').read_text()
    controller4 = (HERE / 'baseline32k-large-grpo-cycle-controller-v4.py').read_text()
    assert controller4.replace('cycle-worker-v4.py', 'cycle-worker-v3.py') == controller3
    assert not any(name.split('.')[0] in ('torch','transformers','pynvml','numpy') for name in sys.modules)
    output = HERE / 'baseline32k-large-grpo-cycle-temporal-CPU-proof-v1.json'
    paths = [path, Path(__file__).resolve(), HERE / 'baseline32k-large-grpo-cycle-worker-v4.py', HERE / 'baseline32k-large-grpo-cycle-controller-v4.py', ROOT / 'grpo_workstation_lab/adapters/qat_serial_segment_schedule_v1.py']
    value = dict(passed=True, CPU_only=True, CPU_core=45, RAM_limit_bytes=512*2**20, seconds=time.monotonic()-began,
        original_schedule_function_compiled_unchanged=True, original_tuple_values_and_order_unchanged=True,
        ranks=6, parity_backward_completed_stub_passes=total_passes, reload_completed_stub_passes=reload_passes,
        retained_failed_stub_passes=failed_passes, real_and_padding_metadata_checked=True,
        original_reload_return_preserved=True, whole_worker_inverse_outside_routes_and_metadata=True,
        whole_controller_inverse_outside_worker_route=True, framework_GPU_Docker_calls=0,
        runtime_qualified=False, numeric_or_training_quality_qualified=False,
        source_sha256={str(p):sha(p) for p in paths}, host_timestamps_not_GPU_completion=True,
        no_uniform_per_pass_FLOP_distribution=True, actual_K6_and_original_cost_review_pending=True)
    with output.open('x') as stream: json.dump(value, stream, indent=2); stream.write('\n')
    print(json.dumps(value))


if __name__ == '__main__': main()
