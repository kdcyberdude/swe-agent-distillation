from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_global_native_pack_pipeline as candidate
from benchmarks.training_perf.test_large_sft_token_pipeline_loss_readout import losses_fixture


def test_actual_stage_constructor_selects_admitted_global_class_without_changing_parent(monkeypatch):
    calls=[];original=candidate.parent.GlobalLayer
    assert candidate._initialize.__globals__['GlobalLayer'] is candidate.native_pack.GlobalLayer
    def factory(*args,**kwargs):
        calls.append((args[2],kwargs));return SimpleNamespace(module=SimpleNamespace(parameters=lambda:()))
    monkeypatch.setitem(candidate._initialize.__globals__,'GlobalLayer',factory)
    execution=candidate.Stage(object(),object(),[59],object(),32212,{True:()},GPU_MLP=())
    assert calls==[(59,dict(GPU_MLP=False))] and execution.rows==[()]
    assert candidate.parent.GlobalLayer is original


def test_actual_document_reset_retains_new_provider_and_resets_original_lifetimes(monkeypatch):
    calls=[];totals=[]
    original=candidate.parent.stage.fast.global_layer.provider
    def provider(layer,torch,total,device):calls.append((layer.index,total));return 'core','new frame'
    monkeypatch.setattr(candidate._global,'provider',provider)
    execution=object.__new__(candidate.Stage);execution.torch=object()
    layer=SimpleNamespace(index=59,saved_fields={},fields=None,
        values=SimpleNamespace(closed=True,device='device',begin=totals.append))
    execution.layers=[layer];execution.reset(32101,{True:('position',)})
    assert calls==[(59,32101)] and totals==[32101] and layer.frame=='new frame'
    assert layer.positions==('position',) and layer.mode=='control' and layer.replay_calls==0
    assert candidate.parent.stage.fast.global_layer.provider is original


@pytest.mark.parametrize('optimized',[False,True])
def test_finish_rejects_old_provider_after_a_reset(monkeypatch,optimized):
    export=(lambda:False) if optimized else (lambda:True)
    function=FunctionType((lambda:None).__code__,dict(_native_probability=export),'operation')
    execution=object.__new__(candidate.Stage)
    execution.layers=[SimpleNamespace(index=59,frame=SimpleNamespace(forward_operation=function))]
    monkeypatch.setattr(candidate.parent.Stage,'finish',lambda self:dict(layers=[]))
    if optimized:assert execution.finish()['global_native_probability_parts_layers']==[59]
    else:
        with pytest.raises(AssertionError,match='reset lost'):execution.finish()


def test_readout_requires_optimized_provider_in_all180_document_layer_scopes():
    plan,results=losses_fixture()
    for result in results:
        _,first,last=next(row for row in plan['token_stages'] if row[0]==result['rank'])
        for row in result['rows']:
            for doc in row['documents']:
                doc['execution']['global_native_probability_parts_layers']=[i for i in range(first,last) if i%6==5]
    report=candidate.validate_results(plan,results)
    assert report['native_global_forward_dispatch_scopes_checked']==180
    results[5]['rows'][2]['documents'][1]['execution']['global_native_probability_parts_layers'].pop()
    with pytest.raises(AssertionError):candidate.validate_results(plan,results)


def test_successor_requires_source_bound_decoder_and_the_accepted_baseline_job(monkeypatch):
    baseline=dict(path='baseline_job.json',sha256='baseline job')
    evidence={'decoder':dict(admitted=True,source_sha256={'tested.py':'tested'}),
        'baseline':dict(passed=True,all18_native_masked_document_losses_within5percent=True,records=dict(job=baseline))}
    monkeypatch.setattr(candidate.original,'validate_plan',lambda plan:dict(checkpoint_verified=True))
    monkeypatch.setattr(candidate.original.base,'sha',lambda path:path)
    monkeypatch.setattr(candidate.original.base,'read',lambda path:evidence[path])
    plan=dict(global_native_probability_parts_forward=True,source_sha256={'tested.py':'tested'},
        native_pack_decoder_admission=dict(path='decoder',sha256='decoder'),baseline_pipeline_job=baseline,
        baseline_pipeline_pilot_acceptance=dict(path='baseline',sha256='baseline'))
    assert candidate.validate_plan(plan)==dict(checkpoint_verified=True)
    with pytest.raises(AssertionError):candidate.validate_plan({**plan,'baseline_pipeline_pilot_acceptance':None})
    with pytest.raises(AssertionError):candidate.validate_plan({**plan,'source_sha256':{'tested.py':'changed'}})
    evidence['baseline']['records']['job']=dict(path='other_job',sha256='other job')
    with pytest.raises(AssertionError):candidate.validate_plan(plan)
