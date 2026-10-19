import io
import json

import pytest

import inference_adk_31b_mtp_history as controller
import inference_adk_metrics_10m as metrics
from test_inference_adk_31b_cast_policy_prefix import rows as placements
from test_inference_adk_31b_mtp_bootstrap import runtime


@pytest.mark.parametrize('phase',controller.PHASES)
def test_actual_phase_spec_uses_distinct_ports_without_changing_model_settings(phase):
    ports=dict(zip(controller.PHASES,(20734,20735,20736)))
    original=dict(history_ports=ports,overrides=dict(port=20734,model='unchanged',context_length=32768))
    actual=controller.phase_spec(original,phase)
    assert actual['overrides']==dict(port=ports[phase],model='unchanged',context_length=32768)
    assert original['overrides']['port']==20734 and actual['overrides'] is not original['overrides']


def test_shared_engine_port_rejected_before_child_normalization():
    with pytest.raises(ValueError):controller.phase_spec(dict(history_ports=dict.fromkeys(controller.PHASES,20734)),'MTP')


@pytest.mark.parametrize('interrupt',[TimeoutError('expired'),KeyboardInterrupt()])
def test_child_gets_graceful_termination_before_parent_propagates_failure(monkeypatch,interrupt):
    events=[]
    class Process:
        def wait(self,timeout):
            events.append(('wait',timeout))
            if timeout==350:raise interrupt
            return 0
        def poll(self):return None
        def terminate(self):events.append('terminate')
    monkeypatch.setattr(controller.subprocess,'Popen',lambda *a,**kw:Process())
    with pytest.raises(type(interrupt)):controller.run_child(['bounded-child'],None)
    assert events==[('wait',350),'terminate',('wait',45)]


def reply(change=False):
    top={str(i):float(i) for i in range(5)}
    if change:top['0']=.0006
    return dict(choices=[dict(index=0,token_ids=[1,2],text='natural',finish_reason='stop',
        logprobs=dict(top_logprobs=[top,top]))],usage=dict(prompt_tokens=2,completion_tokens=2,prompt_tokens_details=dict(cached_tokens=0)))


@pytest.mark.parametrize('phase,fault',[('native_before',None),('MTP',None),('MTP','probability'),('MTP','preempt')])
def test_real_screen_first_difference_and_native_observer_cleanup(tmp_path,monkeypatch,phase,fault):
    base=controller.mtp.base;calls=[];reference={i:dict(reply=reply()) for i in controller.SESSIONS}
    monkeypatch.setattr(base,'histories',lambda _: [[1,2]]*6)
    monkeypatch.setattr(base.pipeline.b1,'actual_workers',lambda _:[])
    monkeypatch.setattr(base.partition,'verify_placement',lambda *a:None)
    monkeypatch.setattr(base,'wait_for_board_tail',lambda *a:{})
    monkeypatch.setattr(controller,'urlopen',lambda *a,**kw:io.BytesIO(f'vllm:num_preemptions_total{{engine="0"}} {int(fault=="preempt")}\n'.encode()))
    def post(port,route,payload):
        if route=='collective_rpc':
            if payload['method']=='gemma31b_partition_witness':return dict(results=placements())
            if payload['method']=='gemma31b_history_witness':
                return dict(results=[dict(rank=i,runner_module='vllm.v1.worker.gpu.model_runner',
                    speculative_config_present=False,speculator=None,scheduler_class=controller.SCHEDULER,
                    engine_token_capacity=2048,pipeline_batches=7) for i in range(6)])
            rows=runtime(payload['kwargs']['reset'] is False)
            for row in rows:
                row.update(local_draft_config_hook_installed=True,local_draft_config=None)
            rows[-1]['local_draft_config']=dict(target_PP=6,draft_PP=1,draft_TP=1,draft_DP=1,
                actual_global_PP=6,actual_last_PP=True,forced_attention_backend='TRITON_ATTN',native_validation_not_bypassed=True)
            return dict(results=rows)
        calls.append(payload);assert payload['temperature']==0 and payload['seed']==42 and payload['max_tokens']==2048
        assert 'min_tokens' not in payload and 'ignore_eos' not in payload
        with (tmp_path/'mtp_history_steps.jsonl').open('a') as f:
            f.write(json.dumps(dict(phase=phase,total_tokens=1,scheduled=dict(real=1),token_budget=1024,
                engine_capacity=2048,pipeline_batches=7,speculative=phase=='MTP'))+'\n')
        return reply(fault=='probability')
    monkeypatch.setattr(controller,'post',post)
    closed=[]
    class Observer:
        def __init__(self,*a,**kw):pass
        def start(self):pass
        def close(self):closed.append(True)
    for name in ('HardwareCollectors','Sampler','ServerSamples'):monkeypatch.setattr(metrics,name,Observer)
    monkeypatch.setattr(metrics,'wait_for_samples',lambda *a:None)
    invoke=lambda:metrics.observe_campaign(lambda *a,**kw:controller.screen(*a,**kw,
        spec=dict(serving_gpu_uuids=[],pp_layer_partition=[]),phase=phase,reference={} if phase=='native_before' else reference),
        [],dict(port=1,model='31B',minutes=10),tmp_path,None,[])
    if fault=='preempt':
        with pytest.raises(ValueError,match='preemptions'):invoke()
        assert not calls
    else:
        result=invoke();assert result['phase_numerical_gate_passed']==(fault is None)
        assert result['completed_responses']==(1 if fault=='probability' else 2)
        assert not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
    assert len(closed)==3 and 'cleanup_after' in json.loads((tmp_path/'performance/window.json').read_text())
