from types import FunctionType,SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_token_pipeline_layer_capture as candidate


def test_snapshot_keeps_native_tail_values_returns_and_first_occurrence_only(tmp_path):
    class Layer:
        index=9;total=candidate.TOTAL
        def forward(self,value,start):return value+1
        def backward(self,start,incoming,parameters):return incoming*2,parameters
    layer=Layer();capture=candidate.Capture(torch,tmp_path,0,[9],{})
    value=torch.ones((1,468,5376),dtype=torch.bfloat16);parameters=object()
    with candidate.binding(capture,[layer]):
        assert torch.equal(layer.forward(value,31744),value+1)
        gradient,returned=layer.backward(31744,value,parameters)
        assert torch.equal(gradient,value*2) and returned is parameters
        layer.forward(value+3,31744)
    assert len(capture.records)==3 and capture.restored
    assert not {'forward','backward'}&set(layer.__dict__)
    saved=load_file(str(tmp_path/'rank0.layer9.root.31744.safetensors'))['root']
    assert torch.equal(saved,value)


def test_failed_capture_restores_methods_and_cli_keeps_pinned_symlink(tmp_path,monkeypatch):
    class Layer:
        index=59;total=candidate.TOTAL
        def forward(self,value,start):raise RuntimeError('retained failure')
        def backward(self,*args):raise AssertionError('unused')
    layer=Layer();capture=candidate.Capture(torch,tmp_path,5,[59],{})
    with pytest.raises(RuntimeError):
        with candidate.binding(capture,[layer]):layer.forward(torch.ones((1,468,5376),dtype=torch.bfloat16),31744)
    assert capture.restored and not {'forward','backward'}&set(layer.__dict__)
    disk=tmp_path/'disk';disk.mkdir();alias=tmp_path/'results';alias.symlink_to(disk,target_is_directory=True)
    plan=alias/'plan.json';plan.write_text('{}\n');output=tmp_path/'worker';calls=[]
    monkeypatch.setattr('sys.argv',['worker','--plan',str(plan),'--output',str(output)])
    def controller(path,output):CALLS.append((path,output))
    base=SimpleNamespace(controller=controller,CALLS=calls)
    execute=FunctionType(candidate.main.__code__,{**candidate.main.__globals__,'base':base},'main')
    execute()
    assert calls==[(plan.absolute(),output)] and plan.absolute()!=plan.resolve()
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.parent.validate_plan
