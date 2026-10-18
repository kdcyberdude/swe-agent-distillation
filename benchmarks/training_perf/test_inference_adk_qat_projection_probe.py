import pytest
import torch

import inference_adk_qat_projection_probe as probe


@pytest.mark.parametrize('name,parts', [
    ('layers.0.self_attn.qkv_proj', ['q','k','v']),
    ('layers.15.mlp.gate_up_proj', ['gate','up']),
    ('layers.15.mlp.down_proj', ['down']),
])
def test_original_fused_weights_preserve_checkpoint_matrix_order_and_scales(name,parts):
    values={}
    prefix=name.rsplit('.',1)[0]
    for index,part in enumerate(parts):
        base='model.language_model.'+prefix+'.'+part+'_proj'
        values[base+'.weight_packed']=torch.full((index+1,4), index+8, dtype=torch.int32)
        values[base+'.weight_scale']=torch.full((index+1,1), index+1., dtype=torch.bfloat16)
    class File:
        def get_tensor(self,key):return values[key]
    packed,scales=probe.original_weights(File(),name)
    expected=[index for index in range(len(parts)) for _ in range(index+1)]
    assert packed[:,0].tolist()==[index+8 for index in expected]
    assert scales[:,0].tolist()==[index+1 for index in expected]
    assert packed.dtype==torch.int32 and scales.dtype==torch.bfloat16
    assert not torch.cuda.is_initialized()


def test_projection_precision_rejects_reduced_accumulation(monkeypatch):
    for name in ('allow_tf32','allow_bf16_reduced_precision_reduction','allow_fp16_reduced_precision_reduction'):
        monkeypatch.setattr(torch.backends.cuda.matmul,name,True)
    probe.configure_precision()
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    assert not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
    assert not torch.cuda.is_initialized()


def test_significant_outliers_report_original_query_row_and_output_column():
    exact=torch.arange(20,dtype=torch.float64).reshape(4,5)
    value=exact.to(torch.bfloat16);value[1,3]+=1
    result=probe.scored_error(exact,value,torch.tensor([0,2,4,6]))
    assert result['largest_errors'][0]==dict(row=2,column=3,absolute_error=1.,reference=8.,actual=9.)
    assert not result['passed']


@pytest.mark.parametrize('failure', [None,'body','model_parallel'])
def test_world1_uses_native_configuration_context_and_cleans_up_on_failure(monkeypatch,tmp_path,failure):
    import vllm.distributed as distributed
    from vllm.config import get_current_vllm_config
    observed=[]
    def initialize(**kwargs):
        assert get_current_vllm_config().device_config.device_type=='cuda'
        assert kwargs==dict(world_size=1,rank=0,local_rank=0,backend='nccl',
            distributed_init_method='file://'+str(tmp_path/'world'))
        observed.append('world')
    def model_parallel(**kwargs):
        assert get_current_vllm_config().parallel_config.data_parallel_size==1
        assert kwargs==dict(tensor_model_parallel_size=1,pipeline_model_parallel_size=1)
        observed.append('model_parallel')
        if failure=='model_parallel':raise RuntimeError('planned failure')
    monkeypatch.setattr(distributed,'init_distributed_environment',initialize)
    monkeypatch.setattr(distributed,'initialize_model_parallel',model_parallel)
    for attr,label in [('destroy_model_parallel','destroy_model'),('destroy_distributed_environment','destroy_world')]:
        monkeypatch.setattr(distributed,attr,lambda label=label:observed.append(label))
    def exercise():
        with probe.replica_world(tmp_path/'world'):
            assert get_current_vllm_config().device_config.device_type=='cuda'
            if failure=='body':raise RuntimeError('planned failure')
    if failure:
        with pytest.raises(RuntimeError,match='planned failure'):exercise()
    else:exercise()
    assert observed==['world','model_parallel','destroy_model','destroy_world']
    with pytest.raises(AssertionError,match='Current vLLM config is not set'):get_current_vllm_config()
    assert not torch.cuda.is_initialized()
