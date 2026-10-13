"""Joined dual-BF16 probability-pack sibling with global query256/KV batch1.

Local query1024/KVbatch4 remains unchanged. Smaller global planes change query
reduction grouping; memory/performance and numerical evidence are provisional.
"""
import ast
import hashlib
import inspect
from pathlib import Path

try:
    from . import large_sft_joined_pack_attention as packed
except ImportError:
    import large_sft_joined_pack_attention as packed

LENGTHS = packed.LENGTHS
PACKED_SHA = '5b6dc17c7d767087affa1ae79c8febd40da2975445cacd6308bb6bbf0a8b1e44'
BEFORE = '    tile = 512 if window is None else 1024\n'
AFTER = '    tile = 256 if window is None else 1024\n'


def source():
    if hashlib.sha256(Path(packed.__file__).read_bytes()).hexdigest() != PACKED_SHA:
        raise ValueError('Frozen probability-pack provider changed')
    original = packed.source()
    if original.count(BEFORE) != 1 or AFTER in original:
        raise ValueError('Exact global query256 seam required')
    changed = original.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != original:
        raise ValueError('Whole query256 inverse failed')
    ast.parse(changed)
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit joined pack256 admission required')
    factory = inspect.getsource(packed.create)
    scope = {**packed.__dict__, 'source': source}
    exec(compile(factory, str(Path(__file__).resolve()) + ':factory', 'exec'), scope)
    result = scope['create'](torch, enabled=True)
    result.candidate_arithmetic += '; global query256/KVbatch1; local query1024/KVbatch4 unchanged'
    return result
