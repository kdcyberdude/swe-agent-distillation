from dataclasses import dataclass,replace
from types import SimpleNamespace as NS

import pytest

from inference_31b_mtp_local_config import local_draft_config
import inference_adk_31b_mtp_local_bootstrap as controller
from test_inference_adk_31b_mtp_bootstrap import runtime


@dataclass
class Parallel:
    tensor_parallel_size:int=1
    pipeline_parallel_size:int=6
    data_parallel_size:int=1


@dataclass
class Config:
    parallel_config:object
    model_config:object
    speculative_config:object
    attention_config:object


@pytest.mark.parametrize('fault',[None,'targetPP','targetquant','draftquant','backend','verifier'])
def test_only_local_assistant_changes_and_native_validation_remains_active(fault):
    model=NS(quantization='compressed-tensors',dtype='torch.bfloat16');draft=NS(quantization=None,dtype='torch.bfloat16')
    spec=NS(method='mtp',num_speculative_tokens=1,rejection_sample_method='standard',draft_model_config=draft)
    target=Config(Parallel(),model,spec,NS(backend=NS(name='TRITON_ATTN')))
    if fault=='targetPP':target.parallel_config.pipeline_parallel_size=3
    if fault=='targetquant':model.quantization=None
    if fault=='draftquant':draft.quantization='compressed-tensors'
    if fault=='backend':target.attention_config.backend.name='FLASH_ATTN'
    if fault=='verifier':spec.rejection_sample_method='greedy'
    calls=[]
    def native_replace(value,**kw):calls.append((value,kw));return replace(value,**kw)
    if fault:
        with pytest.raises(ValueError):local_draft_config(target,native_replace)
        assert not calls
    else:
        local=local_draft_config(target,native_replace)
        assert target.parallel_config.pipeline_parallel_size==6 and target.model_config is model
        assert local.parallel_config.pipeline_parallel_size==1 and local.model_config is draft
        assert local.attention_config is target.attention_config and local.speculative_config is spec
        assert len(calls)==2
        def rejected(value,**kw):raise NotImplementedError('native validation')
        with pytest.raises(NotImplementedError,match='native validation'):local_draft_config(target,rejected)


@pytest.mark.parametrize('failure',[False,True])
def test_private_controller_bindings_are_restored(monkeypatch,failure):
    old=controller.base.EXTENSION,controller.base.validate_runtime
    def run(*a):
        assert controller.base.EXTENSION==controller.EXTENSION and controller.base.validate_runtime is controller.validate_runtime
        if failure:raise ValueError('initialization')
        return 'bounded'
    monkeypatch.setattr(controller.base,'run',run)
    if failure:
        with pytest.raises(ValueError,match='initialization'):controller.run(None,{})
    else:assert controller.run(None,{})=='bounded'
    assert (controller.base.EXTENSION,controller.base.validate_runtime)==old


@pytest.mark.parametrize('fault',[None,'target','global','nonlast','hook'])
def test_actual_target_and_local_draft_runtime_must_both_match(fault):
    rows=runtime()
    for row in rows:row.update(local_draft_config_hook_installed=True,local_draft_config=None)
    rows[-1]['local_draft_config']=dict(target_PP=6,draft_PP=1,draft_TP=1,draft_DP=1,
        actual_global_PP=6,actual_last_PP=True,forced_attention_backend='TRITON_ATTN',native_validation_not_bypassed=True)
    if fault=='target':rows[-1]['local_draft_config']['target_PP']=1
    if fault=='global':rows[-1]['local_draft_config']['actual_global_PP']=1
    if fault=='nonlast':rows[0]['local_draft_config']=rows[-1]['local_draft_config']
    if fault=='hook':rows[0]['local_draft_config_hook_installed']=False
    if fault:
        with pytest.raises(ValueError):controller.validate_runtime(rows,after=True)
    else:controller.validate_runtime(rows,after=True)
