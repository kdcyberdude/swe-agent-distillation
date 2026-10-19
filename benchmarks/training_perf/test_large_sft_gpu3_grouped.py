import inspect
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_gpu3_grouped_probe as probe
from benchmarks.training_perf import large_sft_owner_suffix3_frame as owner
from benchmarks.training_perf import large_sft_gpu3_model_client as client
from benchmarks.training_perf.test_large_sft_global_setup_cache import provider_fixture
from benchmarks.training_perf.test_large_sft_single_KV_frame import Statistics


def test_grouped_owner_preserves_four_forward_heads_and_three_physical_statistics():
    text=owner.source().replace('(1,2,3),32140','(0,1,2,3),32140',1).replace('stream.compute(total,3)','stream.compute(total,4)',1)
    assert text==owner.high.single_frame.source()
    torch=SimpleNamespace(float32='FP32');cursor=SimpleNamespace(window=('forward',41))
    state=owner.one.ownership.State(torch,cursor,12288,(1,2,3),32140);values=[Statistics() for _ in range(4)]
    for value in values:state.export(value,12032,256)
    cursor.window=('backward',41)
    with state.compute(12288,3):
        assert [state.take(12032,256) for _ in range(3)]==values[1:][::-1]
    state.finish();assert state.stored==state.consumed==3


def test_grouped_provider_has_fresh_context_and_slices_only_physical_zero(monkeypatch):
    import torch
    provider_fixture(monkeypatch,torch)
    monkeypatch.setattr(torch.cuda,'current_device',lambda:4)
    layer=SimpleNamespace(index=41,mode='candidate')
    frame,state=owner.provider(layer,torch,32212,torch.device('cuda',4))
    assert state.owned_heads==(1,2,3)
    closure=inspect.getclosurevars(type(frame).begin_backward).nonlocals
    assert closure['stream'] is state and closure['total']==32212
    operation=inspect.getclosurevars(frame.backward_operation).nonlocals['operation']
    assert frame.backward_operation.__globals__['_joint'] is operation.__globals__['_joint']
    assert not torch.cuda.is_initialized()


def test_fixed_model_client_rebinds_role_and_releases_banks_without_CUDA():
    class Bank:pass
    device=SimpleNamespace(type='cuda',index=4);main=object()
    cuda=SimpleNamespace(Stream=lambda **kwargs:SimpleNamespace(synchronize=lambda:None),
        current_stream=lambda device:main,set_device=lambda rank:None)
    torch=SimpleNamespace(device=lambda *args:device,cuda=cuda,uint8='u8',empty=lambda *args,**kwargs:Bank())
    dist=SimpleNamespace(get_rank=lambda:4)
    instance=client.Client(torch,dist,object(),3,object())
    assert instance.helper==3 and len(instance.reply_buffers)==2 and instance.reply_stream is main
    assert client.Client.__mro__.index(client.model.Client)<client.Client.__mro__.index(client.wire.Client)
    assert client.fixed_submit.__globals__['HEADS']=={3:0}
    instance.closed=True
    report=instance.finish();assert report['fixed_reply_banks_released'] and report['reply_bank_main_stream_preserved']


def test_cost_gate_uses_grouped_operation_and_model_banks_with_unchanged_helper_kernel():
    assert probe.owner_gate.__globals__['grouped_forward'] is probe.grouped_forward
    assert probe.owner_gate.__globals__['wire'].Client is client.Client
    assert probe._rank.__globals__['word_gate'] is probe.reference
    assert probe._rank.__globals__['wire'].Server is probe.parent.wire.Server
    assert probe.owner_gate.__code__.co_consts.count((2,3))==0
