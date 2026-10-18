"""Keep every useful product/native schedule; isolate excluded replay precision."""
import inspect
from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_gradient_layout as current
from benchmarks.training_perf import small_sft_qk_replay_half as candidate


@pytest.mark.parametrize('arch,heads',[(8,4),(12,1)])
def test_only_conditional_QK_statement_changes(arch,heads):
    from torch._library.custom_ops import OPDEF_TO_LIB
    proxy = ModuleType('CPU_half_QK_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    before = dict(OPDEF_TO_LIB)
    native = current.build(proxy,column_output=False)
    changed = candidate.build(proxy)
    assert changed.source == native.source
    assert changed.forward.__code__.co_code == native.forward.__code__.co_code
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code == native.vjp.__globals__['_accumulate'].__code__.co_code
    assert changed.proof['group_heads'] == native.proof['group_heads'] == heads
    source = changed.vjp.__globals__['SOURCE']
    original = native.vjp.__globals__['SOURCE']
    assert source.replace(candidate.LOOP_AFTER,candidate.LOOP_BEFORE,1).replace(candidate.AFTER,candidate.BEFORE,1) == original
    assert source.count(candidate.LOOP_AFTER) == 1 and changed.proof['excluded_QK_explicit_unroll']
    assert source.index('dp=tl.dot(g,v,dp)') < source.index('if tl.sum(active') < source.index(candidate.AFTER)
    assert 'score=tl.full((BM,BN),0.,tl.float32)' in source
    assert source.count('tl.float16') == 3 and '65536' not in source
    assert OPDEF_TO_LIB.keys() == before.keys() and all(OPDEF_TO_LIB[k] is v for k,v in before.items())
    assert not torch.cuda.is_initialized()
    with pytest.raises(ValueError,match='Exact conditional'):
        candidate.rewrite(source)


def test_full_vjp_probe_controls_samples_and_original_caps():
    from benchmarks.training_perf import small_sft_qk_replay_half_probe as probe
    source = probe.rewrite(inspect.getsource(probe.parent.main))
    assert "('control_before',current),('half_qk',changed),('control_after',current)" in source
    assert 'range(7)' in source and 'relative <= .02' in source and 'scaled_peak <= .20' in source
    assert 'import small_sft_score_activity as activity' not in source
    compile(source,'half_QK_probe','exec')
