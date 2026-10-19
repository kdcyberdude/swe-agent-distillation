from pathlib import Path

from benchmarks.training_perf import large_sft_single_bf16_high_PDS as kernel
from benchmarks.training_perf import large_sft_single_bf16_high_frame as frame
from benchmarks.training_perf import large_sft_single_bf16_high_probe as probe


def test_actual_CUDA_keeps_high_rounding_and_reduction_with_no_low_stores():
    source=kernel.source()
    assert '*reinterpret_cast<Output*>(pl+base+column)' not in source
    assert '*reinterpret_cast<Output*>(dl+base+column)' not in source
    assert 'auto pl=ph,dh=at::empty_like(ph),dl=dh;' in source
    assert '*reinterpret_cast<Output*>(ph+base+column)=phi;' in source
    assert '*reinterpret_cast<Output*>(dh+base+column)=dhi;' in source
    assert frame._scope['persistent'].kernel is kernel
    assert frame._scope['persistent'].source is frame.global_layer.persistent.source
    assert probe.run.__code__ is probe.parent.run.__code__
    assert probe.run.__globals__['candidate'] is frame
    assert probe.run.__globals__['_full_reference'] is probe.parent.full_reference
    # Execute the same post-frame statistics lookup as the real proof.
    owner=probe.run.__globals__['candidate'].parent.global_layer.current.ownership
    assert owner is frame.global_layer.current.ownership and owner.planes(32212)>0


def test_new_binding_never_writes_the_original_live_extension_directory(monkeypatch):
    calls=[]
    monkeypatch.setitem(kernel._scope,'bind',lambda torch,path:calls.append((torch,path)) or 'backend')
    assert kernel.bind('torch','/alex/gemma_swe_artifacts/original_PDS_build')=='backend'
    assert calls==[('torch',str(Path('/alex/gemma_swe_artifacts/single_BF16_high_PDS_build_v1')))]


def test_full_control_never_uses_the_dual_product_with_aliased_low_planes(monkeypatch):
    token_frame=object();single_control=object()
    monkeypatch.setattr(frame,'_provider',lambda *args:('unsafe-dual-control',token_frame))
    monkeypatch.setattr(frame.single,'create',lambda torch,enabled:single_control)
    assert frame.provider(None,None,32212,None)==(single_control,token_frame)
