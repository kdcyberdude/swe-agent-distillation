"""Select the operation-qualified sparse score kernel in the original runner."""
import hashlib
import json
import os
from pathlib import Path
import sys


def create(torch, *, enabled=False, tile=None):
    if enabled is not True or tile not in (2, 4):
        raise ValueError('Original architecture-selected score tiles required')
    import small_sft_sparse_score as provider
    original = provider.rewrite
    sources = []

    def recorded(source):
        changed = original(source)
        sources.append(hashlib.sha256(changed.encode()).hexdigest())
        return changed

    provider.rewrite = recorded
    try:
        attention = provider.create(torch, enabled=True, tile=1)
    finally:
        provider.rewrite = original
    if len(sources) != 1:
        raise RuntimeError('Expected one private sparse score kernel binding')
    output = Path(sys.argv[sys.argv.index('--output') + 1])
    output.mkdir(parents=True, exist_ok=True)
    (output / f"rank{os.environ['LOCAL_RANK']}.sparse-score.json").write_text(json.dumps(dict(
        source_rewrites=len(sources), kernel_source_sha256=sources[0],
        scope='Original head4/1 query2048 BF16/F32 provider; only backward QK replay is elided for exactly zero incoming tiles. Full dP/dQ/dK/dV and primal retained.'), indent=2) + '\n')
    return attention
