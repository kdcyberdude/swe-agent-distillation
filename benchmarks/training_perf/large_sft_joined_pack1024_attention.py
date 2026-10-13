"""Probability-pack joined sibling with global query tile 1024, KV batch 1."""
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
AFTER = '    tile = 1024 if window is None else 1024\n'


def source():
    if hashlib.sha256(Path(packed.__file__).read_bytes()).hexdigest() != PACKED_SHA:
        raise ValueError('Frozen probability pack provider changed')
    original = packed.source()
    if original.count(BEFORE) != 1:
        raise ValueError('Exact global query 1024 seam')
    changed = original.replace(BEFORE, AFTER, 1)
    if changed.replace(AFTER, BEFORE, 1) != original:
        raise ValueError('Whole query 1024 inverse')
    ast.parse(changed)
    return changed


def create(torch, *, enabled=False):
    if enabled is not True:
        raise ValueError('Explicit joined pack1024 admission required')
    # The packed factory consults this source through its captured globals.
    factory = inspect.getsource(packed.create)
    scope = {**packed.__dict__, 'source': source}
    exec(compile(factory, str(Path(__file__).resolve()) + ':factory', 'exec'), scope)
    result = scope['create'](torch, enabled=True)
    result.candidate_arithmetic += '; global query 1024, KV batch 1; local unchanged'
    return result
