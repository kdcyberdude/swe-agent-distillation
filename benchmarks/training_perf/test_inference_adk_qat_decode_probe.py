import inspect

import pytest
import torch

import inference_adk_qat_decode_probe as probe


def test_paged_decode_uses_original_queries_and_disjoint_prefix_pages():
    q=torch.arange(32*2*2).reshape(32,2,2).to(torch.bfloat16)
    k=q[:,:1].contiguous();v=k+100
    rows=torch.tensor([0,17,31])
    actual,keys,values,table,lengths,ptr,last=probe.paged_inputs(q,k,v,rows)
    assert torch.equal(actual,q[rows])
    assert lengths.tolist()==[1,18,32] and ptr.tolist()==[0,1,3,5] and last.tolist()==[1,2,16]
    assert table.tolist()==[[0,-1],[1,2],[3,4]]
    for index,length in enumerate(lengths.tolist()):
        pages=table[index,:int(ptr[index+1]-ptr[index])]
        assert torch.equal(keys[pages].reshape(-1,1,2)[:length],k[:length])
        assert torch.equal(values[pages].reshape(-1,1,2)[:length],v[:length])
    assert len(set(table[table>=0].tolist()))==5
    assert not torch.cuda.is_initialized()


def test_partial_final_cache_page_keeps_every_valid_value_and_actual_length():
    q=torch.arange(19*2*2).reshape(19,2,2).to(torch.bfloat16)
    k=q[:,:1].contiguous();v=k+100
    rows=torch.tensor([0,18])
    actual,keys,values,table,lengths,ptr,last=probe.paged_inputs(q,k,v,rows)
    assert torch.equal(actual,q[rows]) and lengths.tolist()==[1,19]
    assert ptr.tolist()==[0,1,3] and last.tolist()==[1,3]
    full=keys[table[1]].reshape(-1,1,2)
    assert torch.equal(full[:19],k) and torch.count_nonzero(full[19:])==0
    assert torch.equal(values[table[1]].reshape(-1,1,2)[:19],v)
    assert not torch.cuda.is_initialized()


def test_native_decode_sets_one_query_per_sequence_and_original_metadata(monkeypatch):
    from vllm.v1.attention.ops import triton_unified_attention as native
    signature=inspect.signature(native.unified_attention);seen={}
    def call(**kwargs):
        signature.bind(**kwargs);seen.update(kwargs);kwargs['out'].copy_(kwargs['q'])
    monkeypatch.setattr(native,'unified_attention',call)
    q=torch.zeros((3,2,2),dtype=torch.bfloat16);k=torch.zeros((5,16,1,2),dtype=torch.bfloat16)
    table=torch.tensor([[0,-1],[1,2],[3,4]],dtype=torch.int32);lengths=torch.tensor([1,18,32],dtype=torch.int32)
    meta=dict(scale=1.,sliding_window=[511,0],logits_soft_cap=0.)
    assert torch.equal(probe.native_call(q,k,k,table,lengths,meta)(),q)
    assert seen['max_seqlen_q']==1 and seen['max_seqlen_k']==32
    assert seen['cu_seqlens_q'].tolist()==[0,1,2,3]
    assert seen['causal'] is True and seen['window_size']==(511,0) and seen['softmax_scale']==1.
    assert seen['block_table'] is table and seen['seqused_k'] is lengths
    assert not torch.cuda.is_initialized()


def test_production_3d_passes_all_original_FP32_scratch_buffers(monkeypatch):
    from vllm.v1.attention.ops import triton_unified_attention as native
    signature=inspect.signature(native.unified_attention);seen={}
    def call(**kwargs):
        signature.bind(**kwargs);seen.update(kwargs);kwargs['out'].copy_(kwargs['q'])
    monkeypatch.setattr(native,'unified_attention',call)
    q=torch.zeros((128,8,256),dtype=torch.bfloat16);k=torch.zeros((128,16,1,256),dtype=torch.bfloat16)
    table=torch.arange(128,dtype=torch.int32)[:,None];lengths=torch.ones(128,dtype=torch.int32)
    meta=dict(scale=1.,sliding_window=[511,0],logits_soft_cap=0.)
    assert torch.equal(probe.native_call(q,k,k,table,lengths,meta,segments=16)(),q)
    assert seen['seq_threshold_3D']==128 and seen['num_par_softmax_segments']==16
    assert seen['softmax_segm_output'].shape==(128,8,16,512)
    for key in ('softmax_segm_max','softmax_segm_expsum'):
        assert seen[key].shape==(128,8,16)
    assert all(seen[key].dtype==torch.float32 for key in ('softmax_segm_output','softmax_segm_max','softmax_segm_expsum'))
    with pytest.raises(ValueError,match='production decode layout'):
        probe.native_call(q,k,k,table,lengths,meta,segments=8)
    assert not torch.cuda.is_initialized()


def test_launcher_rejects_ambiguous_operation_before_admission(tmp_path):
    from inference_adk_qat_attention_probe import run
    with pytest.raises(ValueError,match='one operation'):
        run({},tmp_path,projection=True,decode=True)
