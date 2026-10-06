"""Unqualified six-rank schedule with one real segment per collective round."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from resum_training import Segment


def serialized_segment_schedule(rollouts, advantages, *, rank, world_size):
    """Preserve real segments/ownership; other ranks execute short zero-loss padding."""
    if world_size != 6 or not 0 <= rank < 6:
        raise ValueError("This candidate requires exactly six valid ranks")
    if (len(rollouts) != 6 or len({r.task_id for r in rollouts}) != 1 or
            len({r.rollout_id for r in rollouts}) != 6 or
            any(not r.segments or r.action_count <= 0 for r in rollouts)):
        raise ValueError("Six distinct nonempty rollouts of one task are required")
    flat = [(r, s, advantages[(r.task_id, r.rollout_id)])
        for r in rollouts for s in r.segments]
    first_rollout, first_segment, _ = flat[0]
    padding = Segment(first_segment.input_ids[:2], (False, True), (None, 0.),
        first_segment.resum_segment_index)
    return [(r, s, advantage, True) if index % 6 == rank else
        (first_rollout, padding, 0., False)
        for index, (r, s, advantage) in enumerate(flat)]
