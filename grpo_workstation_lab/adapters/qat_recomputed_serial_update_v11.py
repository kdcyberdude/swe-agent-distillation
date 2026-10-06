"""Factory10 K6 update using existing parallel scheduling and FP32 BF16 reductions."""

from types import FunctionType
import qat_recomputed_serial_update_v10 as _frozen10
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction

for name, value in _frozen10.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value

SOURCE_RECORD = ROOT / 'grpo_workstation_lab/reports/qat_recomputed_serial_update_v11_CPU_candidate.json'
ADMISSIONS = ROOT / 'grpo_workstation_lab/orchestration/recomputed_serial_learner_admissions_v11.json'
CONTRACT = {**CONTRACT, 'kind': 'qat_recomputed_serial_update_v11',
            'schedule': 'parallel_real_segments_tail_2token_padding',
            'bf16_reduced_precision_reduction': False}

for name, value in _frozen10.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _frozen10.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__,
                             value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound


def parallel_segment_schedule(rollouts, advantages, *, rank, world_size):
    if world_size != 6 or not 0 <= rank < 6:
        raise ValueError('Exactly six valid ranks required')
    result = old.resum.segment_schedule(rollouts, advantages, rank=rank, world_size=world_size)
    first = rollouts[0].segments[0]
    padding = old.resum.Segment(first.input_ids[:2], (False, True), (None, 0.), first.resum_segment_index)
    return [entry if entry[3] else (rollouts[0], padding, 0., False) for entry in result]


serialized_segment_schedule = parallel_segment_schedule
_bound_update = update


def update(*args, **kwargs):
    with full_precision_bf16_reduction():
        return _bound_update(*args, **kwargs)


if __name__ == '__main__':
    main()
