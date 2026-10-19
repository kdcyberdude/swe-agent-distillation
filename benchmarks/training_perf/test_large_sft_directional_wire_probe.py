from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_directional_wire_probe as m


def test_composed_bootstrap_preserves_every_original_packet_allocator_and_lifetime_gate():
    assert m.source().replace(m.END_AFTER,m.END,1).replace(m.AFTER,m.BEFORE,1)==m.parent.source()
    assert m.run.__globals__['transport'] is m.transport
    assert m.run.__globals__['validate_plan'] is m.validate_plan
    assert m.run.__globals__['_world_before'] is m.world_before and m.run.__globals__['_world_after'] is m.world_after
    assert m.run.__globals__['_canary'] is m.parent.canary


def test_world_AVG_control_preserves_world_and_retains_first_changed_output(tmp_path):
    api=SimpleNamespace(arange=lambda n,device,dtype:torch.arange(n,dtype=dtype),int32=torch.int32,bfloat16=torch.bfloat16,
        int16=torch.int16,equal=torch.equal,isfinite=torch.isfinite)
    world=object();changed=[False]
    dist=SimpleNamespace(group=SimpleNamespace(WORLD=world),get_world_size=lambda:6,ReduceOp=SimpleNamespace(AVG=object()))
    dist.all_reduce=lambda value,op:value.add_(.25 if changed[0] else .125)
    state=m.world_before(api,dist,3);report={}
    m.world_after(api,dist,state,tmp_path,report)
    assert report['original_world_AVG_control']['all_bytes_exact'] and report['original_world_AVG_control']['finite']
    changed[0]=True
    with pytest.raises(AssertionError,match='Original world AVG changed'):m.world_after(api,dist,state,tmp_path,report)
    assert not report['original_world_AVG_control']['all_bytes_exact']
    assert m.base.sha(report['original_world_AVG_control']['path'])==report['original_world_AVG_control']['sha256']
