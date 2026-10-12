"""Held default-off core replacement at the existing Owner seam.

The existing Owner retains saved tensors, precision regions, manual visit counts,
packing/fill ledgers and cleanup. Only a separately prepared schedule may bind.
Current two-key operation schedules cannot satisfy original-six training.
"""
def bind(owner, schedule, required_keys, *, root_admitted=False):
    if not root_admitted:
        raise RuntimeError('Training graph binding requires separate root admission')
    if schedule.native is not owner.core:
        raise ValueError('Reuse the exact live Owner core and original ledgers')
    if owner.active is not None or owner.closed or schedule.closed or schedule.busy or schedule.failed:
        raise ValueError('Quiescent live Owner and complete graph preparation required')
    keys=frozenset(required_keys)
    if not keys or frozenset(schedule.entries)!=keys:
        raise ValueError('Every exact original-six phase/shape/stride/window key must already exist')
    owner.core=schedule
    return schedule
