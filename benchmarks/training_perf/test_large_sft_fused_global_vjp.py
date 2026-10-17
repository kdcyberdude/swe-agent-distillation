import ast
import pytest
from benchmarks.training_perf import large_sft_fused_global_vjp as candidate


def test_global_source_widens_features_and_all_causal_keys_without_atomic_writes():
    source=candidate.source();ast.parse(source)
    assert '256' not in source and '1024' not in source and '1023' not in source
    assert source.count('first=0')==2 and source.count('head//8')==4
    assert 'range(8)' in source and 'head=kv*8+sibling' in source and 'limit=T' in source
    assert 'atomic' not in source and 'tf32' not in source
    assert source.count('tl.store(DQ')==source.count('tl.store(DK')==source.count('tl.store(DV')==1


def test_global_binding_is_default_off():
    with pytest.raises(ValueError):candidate.create(None)
