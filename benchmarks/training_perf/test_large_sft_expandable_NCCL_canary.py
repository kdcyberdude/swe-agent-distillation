import inspect

import pytest

from benchmarks.training_perf import large_sft_expandable_NCCL_canary as candidate


def test_actual_transport_probe_keeps_original_gradients_routes_reducer_and_caps():
    source=candidate.source();before='        dist.barrier();torch.cuda.synchronize()'
    assert source.replace('        _stage_packets(locals())\n'+before,before,1)==inspect.getsource(candidate.parent.run)
    assert candidate._run.__globals__['_stage_packets'] is candidate.stage_packets
    assert candidate.ORDER==(2,0,3,1,4,5)


def test_wrong_pre_CUDA_allocator_configuration_is_rejected(monkeypatch):
    calls=[];monkeypatch.setattr(candidate,'_run',lambda *args:calls.append(args))
    monkeypatch.setenv('PYTORCH_ALLOC_CONF',candidate.CONFIG)
    plan=dict(allocator_configuration=candidate.CONFIG);candidate.run(plan,'output')
    assert calls==[(plan,'output')]
    monkeypatch.setenv('PYTORCH_ALLOC_CONF','pinned_max_round_threshold_mb:256')
    with pytest.raises(AssertionError):candidate.run(plan,'output')
