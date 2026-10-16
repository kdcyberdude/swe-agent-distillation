"""One measured rank2 update17 snapshot for comparison with retained native17."""
import hashlib
import json
from pathlib import Path
import time

UPDATE = 17
RANK = 2
MAX_BYTES = 50 * 2**20


def snapshot(parameters, names, optimizer, output, rank, repetition):
    """Call immediately after every optimizer.step, before the existing fence.

    E2B adapters and Adam state are replicated. Only rank2 writes, with no new
    collective; peers include its I/O time in their existing final step wait.
    The caller must keep this callback inside the measured optimizer interval.
    """
    if repetition != UPDATE or rank != RANK:
        return
    import torch
    from training_state import export_training_state
    if (len(parameters) != 100 or len(names) != 100
            or any(hasattr(parameter, 'to_local') for parameter in parameters)
            or not torch.distributed.is_initialized() or torch.distributed.get_world_size() != 6
            or torch.distributed.get_rank() != RANK
            or any(float(optimizer.state[parameter]['step']) != UPDATE for parameter in parameters)):
        raise ValueError('Snapshot requires the six-rank replicated E2B update17 state')
    started = time.monotonic()
    destination = Path(output) / 'update17'
    destination.mkdir(exist_ok=False)
    export_training_state(parameters, names, optimizer, destination, rank, gather_adapters=False)
    files = sorted(destination.iterdir())
    byte_count = sum(path.stat().st_size for path in files)
    if byte_count > MAX_BYTES:
        raise RuntimeError('Snapshot exceeded its 50 MiB extra-output bound')
    receipt = {'schema': 'sft_mfu_measured_update_snapshot_v1', 'rank': rank,
               'optimizer_step': repetition, 'bytes': byte_count,
               'export_seconds': time.monotonic() - started,
               'inside_measured_optimizer_interval': True, 'additional_collectives': 0,
               'files_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}}
    with (destination / 'snapshot.json').open('x') as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write('\n')

