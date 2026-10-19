"""Change only independent-head count on SM120; keep the query chunk fixed."""
import inspect
from types import ModuleType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_gradient_layout as current
from benchmarks.training_perf import small_sft_sm120_heads as candidate


@pytest.mark.parametrize('arch,control_heads',[(8,4),(12,1)])
def test_private_head_count_and_unchanged_equations(arch,control_heads):
    from torch._library.custom_ops import OPDEF_TO_LIB
    proxy = ModuleType('CPU_head_count_torch')
    proxy.__dict__.update(vars(torch))
    proxy.cuda = SimpleNamespace(get_device_capability=lambda:(arch,0))
    registry = dict(OPDEF_TO_LIB)
    original_load = current.load
    baseline = current.build(proxy,column_output=False)
    changed = candidate.build(proxy)
    assert baseline.proof['group_heads'] == control_heads and changed.proof['group_heads'] == 4
    assert current.load is original_load
    assert changed.source == baseline.source
    assert changed.proof['score_source_sha256'] == baseline.proof['score_source_sha256']
    assert changed.forward.__code__.co_code == baseline.forward.__code__.co_code
    assert changed.vjp.__globals__['_accumulate'].__code__.co_code == baseline.vjp.__globals__['_accumulate'].__code__.co_code
    assert 'range(0,length,2048)' in changed.source
    assert 'dk_all[head:stop].copy_(dk);dv_all[head:stop].copy_(dv)' in changed.source
    assert 'ACTIVE' not in changed.vjp.__globals__['SOURCE']
    assert OPDEF_TO_LIB.keys() == registry.keys() and all(OPDEF_TO_LIB[k] is v for k,v in registry.items())
    assert not torch.cuda.is_initialized()


def test_probe_keeps_full_vjp_controls_and_seven_samples():
    from benchmarks.training_perf import small_sft_sm120_heads_probe as probe
    changed = probe.rewrite(inspect.getsource(probe.parent.main))
    assert "('control_before',current),('heads4',changed),('control_after',current)" in changed
    assert 'range(7)' in changed and 'relative <= .02' in changed and 'scaled_peak <= .20' in changed
    assert 'import small_sft_score_activity as activity' not in changed
    compile(changed,'head_probe','exec')
