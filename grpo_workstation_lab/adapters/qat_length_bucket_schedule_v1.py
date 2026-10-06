"""K6 collective rounds bucketed by length, preserving every original segment.

This minimizes summed round maxima for equal-speed ranks and monotone token
cost. It does not claim optimality for heterogeneous GPUs or measured speedup.
"""
from qat_serial_segment_schedule_v1 import Segment


def parallel_segment_schedule(rollouts, advantages, *, rank, world_size):
    if world_size != 6 or not 0 <= rank < 6:
        raise ValueError('Exactly six valid ranks required')
    if (len(rollouts) != 6 or len({r.task_id for r in rollouts}) != 1 or
            len({r.rollout_id for r in rollouts}) != 6 or
            any(not r.segments or r.action_count <= 0 for r in rollouts)):
        raise ValueError('Six distinct nonempty rollouts of one task required')
    flat = [(r, s, advantages[(r.task_id, r.rollout_id)])
        for r in rollouts for s in r.segments]
    flat.sort(key=lambda entry: len(entry[1].input_ids), reverse=True)
    first_rollout, first_segment, _ = flat[0]
    padding = Segment(first_segment.input_ids[:2], (False, True), (None, 0.),
        first_segment.resum_segment_index)
    return [(*flat[index], True) if index < len(flat) else
        (first_rollout, padding, 0., False)
        for index in range(rank, ((len(flat) + 5) // 6) * 6, 6)]
