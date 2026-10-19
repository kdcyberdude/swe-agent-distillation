"""Interleave existing sticky-replica lanes without changing their task sequences."""
import hashlib
import itertools


def interleave_lanes(lanes):
    groups = [[] for _ in range(6)]
    for tasks in lanes:
        if tasks:
            rank = int.from_bytes(hashlib.sha256(tasks[0]['instance_id'].encode()).digest()[:4], 'little') % 6
            groups[rank].append(tasks)
    return [tasks for batch in itertools.zip_longest(*groups) for tasks in batch if tasks is not None]
