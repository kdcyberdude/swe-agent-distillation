"""Passive host-clock ledger around unchanged original resident policy passes.

No GPU events, synchronization, tensors, collectives, lease or arithmetic are
created. These CPU brackets include original resident completion checks and
waits; they are not CUDA completion timestamps or intra-pass MFU samples.
"""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
_active = None
_passes = []
_reload_phases = []


def anchor():
    return dict(utc_ns=time.time_ns(), monotonic_ns=time.monotonic_ns())


def snapshot():
    return dict(host_resident_passes=list(_passes), adapter_reload_phases=list(_reload_phases),
                clock_scope='Actual per-rank host wall and monotonic brackets; no added CUDA synchronization.',
                useful_FLOPs=None, GPU_completion_timestamps=None, intra_pass_MFU=None)


class ObservedSchedule(list):
    """The exact original tuple list, with metadata exposed during each yield."""
    def __init__(self, rows, descriptions):
        super().__init__(rows)
        self.descriptions = descriptions
        self.iterations = 0

    def __iter__(self):
        global _active
        iteration = self.iterations
        self.iterations += 1
        phase = ('all_action_parity', 'gradient_accumulation')[iteration] if iteration < 2 else 'unknown_schedule_iteration'
        try:
            for row, description in zip(list.__iter__(self), self.descriptions):
                _active = dict(description, phase=phase, schedule_iteration=iteration)
                yield row
        finally:
            _active = None


def bind_schedule(learner, *, enabled=False):
    if enabled is not True:
        raise ValueError('Default-off actual original learner metadata observer')
    namespace = learner.update.__globals__
    original = namespace['serialized_segment_schedule']

    def scheduled(rollouts, advantages, *, rank, world_size):
        rows = original(rollouts, advantages, rank=rank, world_size=world_size)
        flat = [(rollout, segment, index) for rollout in rollouts
                for index, segment in enumerate(rollout.segments)]
        descriptions = []
        for round_index, ((rollout, segment, index), row) in enumerate(zip(flat, rows)):
            _, executed, _, real = row
            descriptions.append(dict(round_index=round_index, rank=rank,
                real_owner_rank=round_index % world_size, real_segment=real,
                task_id=rollout.task_id, rollout_id=rollout.rollout_id,
                segment_index_within_rollout=index, resum_segment_index=segment.resum_segment_index,
                target_segment_tokens=len(segment.input_ids), target_action_tokens=sum(segment.action_mask),
                executed_segment_tokens=len(executed.input_ids), executed_action_tokens=sum(executed.action_mask),
                useful_segment_tokens=len(segment.input_ids) if real else 0,
                useful_action_tokens=sum(segment.action_mask) if real else 0,
                padding_work_excluded_from_useful_work=not real))
        return ObservedSchedule(rows, descriptions)

    namespace['serialized_segment_schedule'] = scheduled
    resum = namespace['old'].resum
    original_reload = resum.verify_adapter_reload

    def reload(policy, adapter_dir, *, rank):
        global _active
        previous = _active
        _active = dict(phase='adapter_reload_check', rank=rank, real_segment=False,
                       useful_segment_tokens=0, useful_action_tokens=0, round_index=None)
        began, completed = anchor(), False
        try:
            result = original_reload(policy, adapter_dir, rank=rank)
            completed = True
            return result
        finally:
            _reload_phases.append(dict(start=began, end=anchor(), completed=completed, rank=rank))
            _active = previous

    resum.verify_adapter_reload = reload


def observe(callbacks, rank):
    original = callbacks.execution

    @contextmanager
    def execution(target):
        description = dict(_active) if _active is not None else dict(phase='outside_schedule_unknown', real_segment=None)
        began, completed = anchor(), False
        index = len(callbacks.completed_passes)
        error_type = None
        try:
            with original(target):
                yield
            completed = True
        except BaseException as error:
            error_type = type(error).__name__
            raise
        finally:
            row = dict(description, rank=rank, resident_pass_index=index, start=began,
                       end=anchor(), completed=completed, error_type=error_type)
            _passes.append(row)
            if completed:
                callbacks.completed_passes[-1]['host_temporal_ledger'] = row

    callbacks.execution = execution
    return callbacks


def create(*args, **kwargs):
    spec = importlib.util.spec_from_file_location('original_resident_callbacks', HERE / 'baseline32k-large-grpo-cycle-resident-v1.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    callbacks = original.create(*args, **kwargs)
    return observe(callbacks, args[1].get_rank())


if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"dispatch_admitted":false}')
