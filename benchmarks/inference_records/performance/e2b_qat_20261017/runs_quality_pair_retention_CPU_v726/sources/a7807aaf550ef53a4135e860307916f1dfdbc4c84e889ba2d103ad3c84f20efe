import inspect

import pytest
import torch

import inference_adk_qat_local2d as selector


@pytest.mark.parametrize('window,queries,threshold', [((511,0),1,0),([511,0],8,0),((-1,-1),1,128)])
def test_selector_preserves_native_arguments_outputs_and_caller_dict(monkeypatch,window,queries,threshold):
    signature=inspect.signature(selector._NATIVE);seen={};output=object()
    def native(**kwargs):
        signature.bind(**kwargs);seen.update(kwargs);return output
    monkeypatch.setattr(selector,'_NATIVE',native)
    values=dict(q=object(),k=object(),v=object(),out=output,cu_seqlens_q=object(),
        max_seqlen_q=queries,seqused_k=object(),max_seqlen_k=31485,softmax_scale=1.,
        causal=True,window_size=window,block_table=object(),softcap=0.,
        q_descale=None,k_descale=None,v_descale=None,seq_threshold_3D=128,
        num_par_softmax_segments=16,softmax_segm_output=object(),softmax_segm_max=object(),
        softmax_segm_expsum=object())
    assert selector.triton_attn.unified_attention(**values) is output
    assert seen['seq_threshold_3D']==threshold and values['seq_threshold_3D']==128
    assert all(seen[key] is value for key,value in values.items() if key!='seq_threshold_3D')
    assert not torch.cuda.is_initialized()


def test_native_worker_extension_reports_the_installed_policy():
    result=selector.Local2DWorkerExtension().local_attention_policy()
    assert result==dict(installed=True,local_window=[511,0],local_3D_threshold=0)
    assert not torch.cuda.is_initialized()
