import io
import json

import pytest

import inference_adk_31b_mtp_bootstrap as controller
import inference_adk_metrics_10m as metrics
from test_inference_adk_31b_cast_policy_prefix import rows as placements


def runtime(after=True):
    rows=[dict(rank=i,runner_module='vllm.v1.worker.gpu.model_runner',last_PP=i==5,
        speculator='Gemma4Speculator' if i==5 else None,embedding_hook_installed=True,
        standard_verifier_body_unmodified=True,observer_calls=dict(propose=int(after),verify=int(after))) for i in range(6)]
    rows[-1].update(method='mtp',drafts=1,rejection_method='standard',target_quantization='compressed-tensors',
        target_dtype='torch.bfloat16',draft_dtype='torch.bfloat16',draft_quantization=None,
        embedding=dict(shared_native_target_embedding=True,target_embedding_shape=[262144,5376],draft_head_shape=[262144,1024],
            assistant_own_output_head_preserved=True,extra_embedding_weight_bytes=0),
        kv_sharing_targets=[f'model.language_model.layers.{i}.self_attn.attn' for i in (58,58,58,59)])
    return rows


@pytest.mark.parametrize('fault',['KV','head','calls','verifier','quantization','rank',None])
def test_actual_runtime_contract_rejects_wrong_donors_layout_algorithm_or_inactive_speculation(fault):
    rows=runtime()
    if fault=='KV':rows[-1]['kv_sharing_targets'][0]='model.language_model.layers.13.self_attn.attn'
    if fault=='head':rows[-1]['embedding']['draft_head_shape']=[262144,5376]
    if fault=='calls':rows[-1]['observer_calls']['verify']=0
    if fault=='verifier':rows[-1]['rejection_method']='synthetic'
    if fault=='quantization':rows[-1]['target_quantization']=None
    if fault=='rank':rows[0]['speculator']='Gemma4Speculator'
    if fault:
        with pytest.raises(ValueError):controller.validate_runtime(rows,after=True)
    else:
        controller.validate_runtime(rows,after=True);controller.validate_runtime(runtime(False),after=False)


@pytest.mark.parametrize('fault',[None,'loss','repeat','cache'])
def test_public_repeat_first_loss_and_native_observer_cleanup(tmp_path,monkeypatch,fault):
    source=tmp_path/'requests.jsonl';grades=tmp_path/'original_grades.jsonl'
    source.write_text(''.join(json.dumps(dict(dataset='gsm8k',index=i,prompt_token_ids=[i+1,99]))+'\n' for i in controller.CASES))
    grades.write_text(''.join(json.dumps(dict(dataset='gsm8k',index=i,passed=True))+'\n' for i in controller.CASES))
    monkeypatch.setattr(controller,'datasets',lambda _:dict(gsm8k=[dict(answer='####42')]*834))
    monkeypatch.setattr(controller.base.pipeline.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(controller.base.partition,'verify_placement',lambda *a:None)
    monkeypatch.setattr(controller.base,'wait_for_board_tail',lambda *a:{})
    monkeypatch.setattr(controller,'urlopen',lambda *a,**kw:io.BytesIO(b'vllm:num_preemptions_total{engine="0"} 0\n'))
    calls=[]
    def post(port,route,payload):
        if route=='collective_rpc':
            if payload['method']=='gemma31b_partition_witness':return dict(results=placements())
            return dict(results=runtime(not payload['kwargs']['reset']))
        calls.append(payload);assert payload['max_tokens']==512 and payload['temperature']==0 and payload['seed']==42
        assert 'min_tokens' not in payload and 'ignore_eos' not in payload
        choice=dict(index=0,token_ids=[1]*3,text='####0' if fault=='loss' else '####42',finish_reason='stop',
            logprobs=dict(top_logprobs=[{str(i):float(i) for i in range(5)} for _ in range(3)]))
        if fault=='repeat' and len(calls)>4:choice['logprobs']['top_logprobs'][0]['0']=.0006
        return dict(choices=[choice],usage=dict(prompt_tokens=2,completion_tokens=3,prompt_tokens_details=dict(cached_tokens=int(fault=='cache'))))
    monkeypatch.setattr(controller,'post',post)
    closed=[]
    class Observer:
        def __init__(self,*a,**kw):pass
        def start(self):pass
        def close(self):closed.append(True)
    for name in ('HardwareCollectors','Sampler','ServerSamples'):monkeypatch.setattr(metrics,name,Observer)
    monkeypatch.setattr(metrics,'wait_for_samples',lambda *a:None)
    spec=dict(reference_requests=str(source),b1_reference=dict(grades=str(grades)),serving_gpu_uuids=[],pp_layer_partition=[])
    invoke=lambda:metrics.observe_campaign(lambda *a,**kw:controller.screen(*a,**kw,spec=spec),[],
        dict(port=1,model='31b',minutes=10),tmp_path,None,[])
    if fault=='cache':
        with pytest.raises(ValueError):invoke()
    else:
        result=invoke();assert result['initialization_and_native_MTP_proof_passed']==(fault is None)
        assert result['completed_responses']==(1 if fault=='loss' else 5 if fault=='repeat' else 8)
        assert not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
    assert len((tmp_path/'mtp_bootstrap/responses.jsonl').read_text().splitlines())==len(calls)
    assert len(closed)==3 and 'cleanup_after' in json.loads((tmp_path/'performance/window.json').read_text())
