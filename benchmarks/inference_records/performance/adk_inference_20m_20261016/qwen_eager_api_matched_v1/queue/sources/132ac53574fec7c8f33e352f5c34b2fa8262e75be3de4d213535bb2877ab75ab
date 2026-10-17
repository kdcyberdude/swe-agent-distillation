"""Preserve the original six-replica prompt multiset while loading5090s more."""
from inference_bench import make_prompts

COUNTS = {1024: (2, 2, 0, 0, 0, 2),
          4096: (8, 8, 4, 4, 4, 8),
          31488: (1, 1, 1, 1, 1, 1)}


def shard(tokenizer, length, replica):
    if not 0 <= replica < 6:
        raise ValueError("Use only the six comparison replicas")
    counts = COUNTS[length]
    native_count = 6 if length == 4096 else 1
    original = make_prompts(tokenizer, length, native_count) * 6
    start = sum(counts[:replica])
    ids = list(range(start, start + counts[replica]))
    return ids, [original[i] for i in ids]
