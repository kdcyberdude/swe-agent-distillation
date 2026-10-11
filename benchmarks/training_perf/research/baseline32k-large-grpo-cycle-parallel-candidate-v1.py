"""Held private parallel-real schedule integration; no admission or dispatch.

Install after resident2.bind_schedule on the original worker4 private learner.
All original objective, density, backward, AVG, Adam and cleanup functions stay.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / 'baseline32k-large-grpo-cycle-parallel_segment_plan_v1.py'
PLAN_SHA = '099b2a71b5ca5dd2870e0de88b26b95deaef938c7ed2208a149470b72946099a'
SCHEDULE_DESCRIPTION = 'up_to_six_original_real_segments_per_round_final_native_T2_padding'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_plan():
    require(hashlib.sha256(PLAN.read_bytes()).hexdigest() == PLAN_SHA,
            'Exact committed CPU-proved parallel schedule hypothesis')
    spec = importlib.util.spec_from_file_location('original_parallel_segment_plan', PLAN)
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    return plan


def bind(learner, resident, *, enabled=False):
    require(enabled is True, 'Default-off candidate; fresh root source/input/resource admission required')
    namespace = learner.update.__globals__
    require('_baseline32k_parallel_candidate' not in namespace,
            'One private candidate bind after the original resident2 metadata bind')
    original_schedule = namespace['serialized_segment_schedule']
    configure = namespace['configure_policy_factory']
    plan = load_plan()

    def scheduled(rollouts, advantages, *, rank, world_size):
        require(world_size == 6 and rank in range(6), 'Original six-rank collective alignment')
        captured = []
        def original_rows(*args, **kwargs):
            serial = original_schedule(*args, **kwargs)
            require(isinstance(serial, resident.ObservedSchedule), 'Original resident2 schedule observer required')
            captured.append(serial)
            return serial
        rows = plan.parallel_segment_schedule(rollouts, advantages, rank=rank,
            world_size=world_size, original_serialized=original_rows)
        require(len(captured) == 1, 'One unchanged original serial schedule mapping')
        serial = captured[0]
        N = len(serial)
        descriptions = []
        for wave, row in enumerate(rows):
            index = wave * world_size + rank
            original_index = index if index < N else 0
            original_row = list.__getitem__(serial, original_index)
            if index < N:
                require(row is original_row and row[3] is True, 'Exact original real tuple/owner/local order')
            else:
                require(wave == len(rows)-1 and row[3] is False
                    and row[1].input_ids == rollouts[0].segments[0].input_ids[:2]
                    and row[1].action_mask == (False, True) and row[1].old_logprobs == (None, 0.)
                    and row[2] == 0., 'Only unchanged native T2 padding in final wave')
            description = dict(serial.descriptions[original_index], round_index=wave,
                parallel_wave_index=wave, original_flat_segment_index=index if index < N else None,
                padding_reference_original_flat_index=None if index < N else 0,
                original_serial_round_count=N, real_owner_rank=rank if index < N else None,
                real_segment=row[3], executed_segment_tokens=len(row[1].input_ids),
                executed_action_tokens=sum(row[1].action_mask),
                useful_segment_tokens=len(row[1].input_ids) if row[3] else 0,
                useful_action_tokens=sum(row[1].action_mask) if row[3] else 0,
                padding_work_excluded_from_useful_work=not row[3])
            descriptions.append(description)
        return resident.ObservedSchedule(rows, descriptions)

    def configured(name):
        configure(name)
        namespace['CONTRACT'] = dict(namespace['CONTRACT'], schedule=SCHEDULE_DESCRIPTION)

    namespace['serialized_segment_schedule'] = scheduled
    namespace['configure_policy_factory'] = configured
    namespace['CONTRACT'] = dict(namespace['CONTRACT'], schedule=SCHEDULE_DESCRIPTION)
    namespace['_baseline32k_parallel_candidate'] = dict(
        source=str(Path(__file__).resolve()), original_schedule_function=original_schedule,
        original_real_owner_and_local_order_preserved=True, original_loss_world_size_scale=6,
        original_single_direct_GPU_AVG=True, original_all_action_density_gates_unchanged=True,
        numerical_qualified=False, runtime_qualified=False, performance_qualified=False,
        pilot_training_quality_qualified=False, broader_quality_qualified=False,
        dispatch_admitted=False, actual_optimizer_steps=0, actual_complete_cycles=0)
    return namespace['_baseline32k_parallel_candidate']


def worker4_run_tree():
    """A future separately admitted worker can reuse this single private seam."""
    path = HERE / 'baseline32k-large-grpo-cycle-worker-v4.py'
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run')
    source = ast.get_source_segment(path.read_text(), function)
    before = '        modules.resident.bind_schedule(learner, enabled=True)'
    after = before + '\n        parallel_candidate.bind(learner, modules.resident, enabled=True)'
    require(source.count(before) == 1, 'Exactly one original resident2 metadata seam')
    rewritten = source.replace(before, after)
    require(rewritten.replace(after, before) == source,
            'Original native worker4 inverse outside private candidate schedule bind')
    return ast.parse(rewritten)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_framework_calls":0,"dispatch_admitted":false,"runtime_qualified":false}')
