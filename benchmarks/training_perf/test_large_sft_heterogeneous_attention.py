from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_heterogeneous_attention as attention
from benchmarks.training_perf import large_sft_heterogeneous_run as worker


@pytest.mark.parametrize('failed',[False,True])
def test_communicators_close_at_outer_attention_scope_and_preserve_failure(failed):
    events = []
    core = SimpleNamespace(close=lambda **kw:events.append(('close',kw.get('failed',False))))
    @contextmanager
    def original(*args):
        events.append('enter')
        try:yield core,{}
        finally:events.append('restore_attention')
    def run():
        with attention.scope(original)() as pair:
            for _ in range(3):events.append('objective')
            assert pair[0] is core
            if failed:raise RuntimeError('original local failure')
    if failed:
        with pytest.raises(RuntimeError,match='original local failure'):run()
    else:run()
    assert events == ['enter','objective','objective','objective',('close',failed),'restore_attention']


def test_worker_keeps_native_source_inverse_and_prospective_gradient_gate(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    plan = dict(norm_native_reductions=False,saved_decoders_per_group={str(i):1 for i in range(6)})
    run = worker.make_run(plan,SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified
    assert attention.factory(plan).LENGTHS == attention.native.LENGTHS


def test_merged_caller_gradients_preserve_native_dense_strides_and_lifetime():
    originals = tuple(torch.randn(1,13,h,8).transpose(1,2).bfloat16() for h in (32,4,4))
    sizes = (8,1,1)
    remote = tuple(x[:,:n].contiguous() for x,n in zip(originals,sizes))
    local = tuple(x[:,n:].contiguous() for x,n in zip(originals,sizes))
    result = attention.merge_gradients(torch,originals,remote,local)
    for actual,expected in zip(result,originals):
        assert torch.equal(actual,expected) and actual.stride() == expected.stride()
    for value in (*remote,*local):value.zero_()
    assert all(torch.equal(a,b) for a,b in zip(result,originals))
