"""Observe actual native parallel waves; preserve resident math and clocks."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

prior = __import__('baseline32k-large-grpo-cycle-resident-v2')
for name, value in vars(prior).items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in vars(prior).items():
    if isinstance(value, FunctionType) and value.__globals__ is vars(prior):
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function
# The unchanged iterator must share the new module's active metadata clock.
exec(compile(ast.parse(inspect.getsource(prior.ObservedSchedule)), __file__ + ':original_iterator', 'exec'), globals())
_active, _passes, _reload_phases = None, [], []
_original_bind_schedule = bind_schedule


def bind_schedule(learner, *, enabled=False):
    if enabled is not True:
        raise ValueError('Default-off actual native parallel-wave observer')
    namespace = learner.update.__globals__
    original = namespace['serialized_segment_schedule']
    _original_bind_schedule(learner, enabled=True)  # Preserve original reload brackets; its old schedule wrapper is replaced below without execution.

    def scheduled(rollouts, advantages, *, rank, world_size):
        rows = original(rollouts, advantages, rank=rank, world_size=world_size)
        flat = [(rollout, index, segment) for rollout in rollouts for index, segment in enumerate(rollout.segments)]
        if world_size != 6 or len(rows) != (len(flat)+5)//6:
            raise ValueError('Actual native six-rank parallel round count')
        descriptions = []
        for wave, row in enumerate(rows):
            flat_index = wave*6+rank
            real = flat_index < len(flat)
            target_index = flat_index if real else 0
            rollout, call_index, target = flat[target_index]
            if row[3] is not real or row[0] is not rollout:
                raise ValueError('Actual original native real/padding owner identity')
            if real and (row[1] is not target or row[2] != advantages[(rollout.task_id,rollout.rollout_id)]):
                raise ValueError('Exact original real segment and K6 advantage')
            if not real and (row[1].input_ids != target.input_ids[:2] or row[1].action_mask != (False,True)
                or row[1].old_logprobs != (None,0.) or row[2] != 0.):
                raise ValueError('Exact original final native T2 padding')
            descriptions.append(dict(round_index=wave, parallel_wave_index=wave, rank=rank,
                original_flat_segment_index=flat_index if real else None,
                padding_reference_original_flat_index=None if real else 0,
                real_owner_rank=rank if real else None, real_segment=real,
                task_id=rollout.task_id, rollout_id=rollout.rollout_id,
                segment_index_within_rollout=call_index, resum_segment_index=target.resum_segment_index,
                target_segment_tokens=len(target.input_ids), target_action_tokens=sum(target.action_mask),
                executed_segment_tokens=len(row[1].input_ids), executed_action_tokens=sum(row[1].action_mask),
                useful_segment_tokens=len(target.input_ids) if real else 0,
                useful_action_tokens=sum(target.action_mask) if real else 0,
                padding_work_excluded_from_useful_work=not real))
        return ObservedSchedule(rows, descriptions)

    namespace['serialized_segment_schedule'] = scheduled

if __name__ == '__main__':
    print('{"default_off":true,"GPU_calls":0}')
