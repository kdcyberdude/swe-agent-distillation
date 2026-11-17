import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from benchmarks.official_adk.single_gpu import order_tasks,fill_actor_slots
from benchmarks.official_adk.single_gpu_readout import readout,weighted_samples
from benchmarks.training_perf.inference_adk_flops import coefficients,request_flops


@pytest.mark.parametrize('flags,competition,threshold', [
    ([],False,24576), (['--no-competition-settings'],False,24576),
    (['--competition-settings'],True,14336),
])
def test_cli_resolves_compaction_policy_before_hardware_access(monkeypatch, flags, competition, threshold):
    import sys
    from benchmarks.official_adk import single_gpu
    class BeforeHardware(Exception):pass
    for name in ('ROOT','BASE','SOURCE','RECORDS','UUID','IMAGE','TASK_SECONDS','OPTIONS'):
        monkeypatch.setattr(single_gpu,name,getattr(single_gpu,name))
    monkeypatch.setattr(sys,'argv',['single_gpu.py','--output',
        '/alex/gemma_swe_artifacts/compaction-default-test','--gpu-uuid','fixture',*flags])
    def hardware_boundary(command):
        assert single_gpu.OPTIONS.competition_settings is competition
        assert single_gpu.OPTIONS.compaction_tokens == threshold
        raise BeforeHardware
    monkeypatch.setattr(single_gpu,'call',hardware_boundary)
    with pytest.raises(BeforeHardware):single_gpu.main()


def test_runtime_order_keeps_every_canonical_task_and_ignores_outcomes():
    tasks=[dict(number=21,instance_id='fastapi_5077'),dict(number=129,instance_id='rich_4079'),
           dict(number=9,instance_id='fastapi_14492')]
    history=[dict(instance_id='fastapi_5077',elapsed_seconds=10,resolved=True),
             dict(instance_id='rich_4079',elapsed_seconds=50,resolved=False)]
    assert order_tasks(tasks,history)==[tasks[1],tasks[0],tasks[2]]
    assert tasks[0]['number']==21
    assert order_tasks(tasks,[])==tasks


def test_runtime_estimates_use_medians_and_ignore_invalid_times():
    tasks=[dict(instance_id='a'),dict(instance_id='b')]
    history=[dict(instance_id='a',elapsed_seconds=x) for x in [2,2,1000]]
    history += [dict(instance_id='b',elapsed_seconds=x) for x in [5,float('nan'),-1]]
    assert order_tasks(tasks,history)==list(reversed(tasks))


def test_next_actor_starts_while_previous_patch_is_still_grading():
    actor_started=threading.Event();finish_actor=threading.Event()
    actor_done=threading.Event();finish_grade=threading.Event();next_started=threading.Event()
    def evaluate(task):
        if task=='first':
            actor_started.set()
            assert finish_actor.wait(5)
            actor_done.set()
            assert finish_grade.wait(5)
        else:next_started.set()
        return task
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending={};remaining=['first','second']
        try:
            finished=lambda task:task=='first' and actor_done.is_set()
            fill_actor_slots(pool,pending,remaining,1,evaluate,finished)
            assert actor_started.wait(2)
            fill_actor_slots(pool,pending,remaining,1,evaluate,finished)
            assert remaining==['second'] and not next_started.is_set()
            finish_actor.set();assert actor_done.wait(2)
            assert not next(iter(pending)).done()
            fill_actor_slots(pool,pending,remaining,1,evaluate,finished)
            assert next_started.wait(2)
            assert not remaining and not next(iter(pending)).done()
        finally:
            finish_actor.set();finish_grade.set()
        assert {future.result() for future in pending}=={'first','second'}


def test_power_average_uses_elapsed_time_and_rejects_backward_clocks():
    rows=[dict(monotonic=0,gpu=[10]),dict(monotonic=1,gpu=[20]),dict(monotonic=4,gpu=[40])]
    assert weighted_samples(rows,0)==26.25
    with pytest.raises(ValueError,match='monotonic'):weighted_samples(list(reversed(rows)),0)


@pytest.fixture
def closed_run(tmp_path):
    def write(path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data)+'\n')
    model='gemma-4-e2b-it-qat-w4a16-ct';directory=tmp_path/model
    config=dict(text_config=dict(model_type='gemma4_text',hidden_size=2,intermediate_size=3,
        num_hidden_layers=1,layer_types=['full_attention'],num_kv_shared_layers=0,
        global_head_dim=2,head_dim=2,num_attention_heads=1,num_global_key_value_heads=1,
        num_key_value_heads=1,attention_k_eq_v=False,use_double_wide_mlp=False,
        hidden_size_per_layer_input=1,vocab_size=5,sliding_window=4))
    write(tmp_path/'model/config.json',config)
    write(tmp_path/'cohort.json',[dict(number=21,instance_id='fastapi_5077')])
    write(directory/'summary.json',dict(complete=True,elapsed_seconds=10))
    write(directory/'progress.jsonl',dict(task_number=21,instance_id='fastapi_5077',elapsed_seconds=10,
        verification=dict(resolved=False,pytest_exit_code=1),
        official_result=dict(error_message='ContextWindowExceededError')))
    write(directory/'server_config.json',dict(context_length=32768,task_minutes=180,model_dir=str(tmp_path/'model')))
    write(tmp_path/'admission.json',dict(source_sha256={}))
    ep=directory/'episodes/fastapi_5077';write(ep/'actor_isolation.json',dict(uid=20001))
    calls=[dict(type='start',call_id=1,prompt_tokens=4,model_started_ns=100,model='openai/'+model),
           dict(type='finish',call_id=1,finished_ns=1000000000,
                usage=dict(prompt_tokens=4,completion_tokens=2,prompt_tokens_details=None))]
    (ep/'provider_calls.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in calls))
    telemetry=[]
    for at,prompt,generated,cached in [(0,0,0,0),(10,4,2,3)]:
        telemetry.append(dict(monotonic=at,gpu_csv='100,50,2000,300,60',vllm={
            'vllm:prompt_tokens_total{engine="0"}':prompt,
            'vllm:generation_tokens_total{engine="0"}':generated,
            'vllm:prefix_cache_hits_total{engine="0"}':cached}))
    (directory/'telemetry.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in telemetry))
    return tmp_path,model,config


def test_missing_request_cache_details_never_count_cached_work_as_uncached(closed_run):
    run,model,config=closed_run
    result=readout(run,model,Path(__file__).resolve().parents[2])
    exact=request_flops(coefficients(config),4,3,2)['total']/10/(209.5e12)*100
    assert result['useful_matrix_mfu_percent'] is None
    assert result['cached_prompt_tokens']==3
    assert result['useful_matrix_mfu_lower_percent']==pytest.approx(exact)
    assert result['useful_matrix_mfu_upper_percent']>=exact
    assert result['context_rejection_tasks']==1
    assert result['context_rejection_ungraded']==result['other_ungraded']==0


def test_incomplete_cohort_cannot_report_throughput(closed_run):
    run,model,_=closed_run
    (run/model/'summary.json').write_text(json.dumps(dict(complete=False)))
    with pytest.raises(ValueError,match='every selected task'):readout(run,model,Path(__file__).resolve().parents[2])


def test_unmatched_aggregate_counters_do_not_invent_mfu(closed_run):
    run,model,_=closed_run
    path=run/model/'telemetry.jsonl';rows=[json.loads(l) for l in path.read_text().splitlines()]
    rows[-1]['vllm']['vllm:generation_tokens_total{engine="0"}']=3
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    result=readout(run,model,Path(__file__).resolve().parents[2])
    assert result['cache_accounting']=='unavailable'
    assert result['useful_matrix_mfu_lower_percent'] is None


def test_readout_uses_actual_served_adapter_metadata(closed_run):
    run,model,_=closed_run
    repository=Path(__file__).resolve().parents[2]
    assert readout(run,model,repository)['finetuning'] is None
    path=run/model/'server_config.json'
    server=json.loads(path.read_text())
    server.update(adapters=['distilled'],competition_settings=False)
    path.write_text(json.dumps(server))
    unused=readout(run,model,repository)
    assert unused['finetuning'] is False and unused['adapters']==[] and unused['available_adapters']==['distilled']
    calls=run/model/'episodes/fastapi_5077/provider_calls.jsonl'
    rows=[json.loads(line) for line in calls.read_text().splitlines()]
    rows[0]['model']='openai/distilled'
    calls.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    result=readout(run,model,repository)
    assert result['finetuning'] is True and result['adapters']==['distilled']
    assert result['competition_settings'] is False
    assert 'LoRA matrix work excluded' in result['matrix_work_scope']
    server['adapters']=[]
    rows[0]['model']='openai/'+model
    calls.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    path.write_text(json.dumps(server))
    assert readout(run,model,repository)['finetuning'] is False


def test_inference_and_grading_intervals_remain_separate(closed_run):
    run,model,_=closed_run
    path=run/model/'inference_finished.json'
    path.write_text(json.dumps(dict(elapsed_seconds=6)))
    result=readout(run,model,Path(__file__).resolve().parents[2])
    assert result['inference_elapsed_seconds']==6
    assert result['grading_tail_seconds']==4
    # This fixture has aggregate-only cache evidence; never invent exact MFU.
    assert result['inference_useful_matrix_mfu_percent'] is None
    calls=run/model/'episodes/fastapi_5077/provider_calls.jsonl'
    rows=[json.loads(line) for line in calls.read_text().splitlines()]
    rows[-1]['usage']['prompt_tokens_details']={'cached_tokens':3}
    calls.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    exact=readout(run,model,Path(__file__).resolve().parents[2])
    assert exact['inference_useful_matrix_mfu_percent']==pytest.approx(
        exact['useful_matrix_mfu_percent']*10/6)
    path.write_text(json.dumps(dict(elapsed_seconds=11)))
    with pytest.raises(ValueError,match='Inference phase'):readout(run,model,Path(__file__).resolve().parents[2])
