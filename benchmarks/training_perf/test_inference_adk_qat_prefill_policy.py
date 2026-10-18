from types import SimpleNamespace
import pytest
from inference_adk_qat_prefill_policy import wrap


def tensor(shape,dtype='torch.bfloat16'):
    return SimpleNamespace(shape=shape,dtype=dtype)


@pytest.mark.parametrize('window,queries,heads,width,page,dtype,enabled,expected,threshold',[
    ((511,0),1,8,256,16,'torch.bfloat16',True,'native',0),
    ((511,0),128,8,256,16,'torch.bfloat16',True,'native',0),
    ((-1,-1),1,8,512,16,'torch.bfloat16',True,'native',128),
    ((-1,-1),63,8,512,16,'torch.bfloat16',True,'native',128),
    ((-1,-1),64,8,512,16,'torch.bfloat16',True,'candidate',128),
    ((-1,-1),2048,8,512,16,'torch.bfloat16',True,'candidate',128),
    ((-1,-1),64,8,512,16,'torch.bfloat16',False,'native',128),
    ((-1,-1),64,16,512,16,'torch.bfloat16',True,'native',128),
    ((-1,-1),64,8,256,16,'torch.bfloat16',True,'native',128),
    ((-1,-1),64,8,512,32,'torch.bfloat16',True,'native',128),
    ((-1,-1),64,8,512,16,'torch.float16',True,'native',128),
])
def test_actual_policy_routes_and_preserves_native_arguments(window,queries,heads,width,page,dtype,enabled,expected,threshold):
    seen={};marker=object()
    def backend(name):
        def call(**kwargs):seen.update(kwargs);seen['backend']=name;return marker
        return call
    forward=wrap(backend('native'),backend('candidate'));forward.enabled=enabled
    values=dict(q=tensor((128,heads,width),dtype),k=tensor((128,page,1,width),dtype),
        v=tensor((128,page,1,width),dtype),out=marker,window_size=window,max_seqlen_q=queries,
        seq_threshold_3D=128,cu_seqlens_q=object(),softmax_scale=1.,causal=True,extra_native_field=object())
    assert forward(**values) is marker
    assert seen['backend']==expected and seen['seq_threshold_3D']==threshold
    assert values['seq_threshold_3D']==128
    assert all(seen[key] is value for key,value in values.items() if key!='seq_threshold_3D')
    assert forward.selected_calls==int(expected=='candidate')
