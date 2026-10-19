"""Isolate query residency/full feature contraction from online attention math."""
import ast

import pytest

from benchmarks.training_perf import small_sft_query_resident_forward as candidate


def test_only_query_load_and_full_feature_contraction_change():
    original = candidate.native().SOURCE
    changed = candidate.source()
    restored = changed
    for before,after in reversed(candidate.EDITS):
        restored = restored.replace(after,before,1)
    assert restored == original
    tree = ast.parse(changed)
    body = tree.body[0].body
    loop = next(n for n in body if isinstance(n,ast.For))
    load = next(n for n in body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0]) == 'resident_query')
    assert body.index(load) < body.index(loop)
    assert 'Q +' not in ast.unparse(loop) and not any(isinstance(n,ast.For) for n in loop.body)
    assert changed.count('tl.dot(') == 2 and 'score=tl.dot(resident_query,key,score)' in changed
    assert 'probability.to(tl.bfloat16)' in changed and 'tl.float16' not in changed
    assert original[original.index('        score=tl.where'):]==changed[changed.index('        score=tl.where'):]
    with pytest.raises(ValueError,match='Exact'):
        candidate.rewrite(changed)
