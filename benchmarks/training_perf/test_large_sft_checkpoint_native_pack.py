from pathlib import Path
from types import CodeType,FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_checkpoint_native_pack_pipeline as pipeline
from benchmarks.training_perf import large_sft_checkpoint_native_pack_probe as probe
from benchmarks.training_perf import large_sft_token_pipeline_diagnostics as diagnostics
from benchmarks.training_perf.test_large_sft_token_pipeline_loss_readout import losses_fixture


def test_actual_probe_composition_keeps_canonical_loader_and_optimized_global_class(monkeypatch):
    compiled=[];witnesses=[]
    original_compile=probe.canonical.canonical.probe_compile
    def capture(source,filename,mode):
        actual=original_compile(source,filename,mode)
        run=next(value for value in actual.co_consts if isinstance(value,CodeType) and value.co_name=='run')
        assert '_verify_checkpoint_scalars' in run.co_names
        assert 'expected_checkpoint_layer_scalar_sha256' in run.co_consts
        compiled.append(actual)
        return compile('def run(plan,output):\n _witness(_verify_checkpoint_scalars,layer.Layer)\n',filename,mode)
    monkeypatch.setattr(probe.canonical.canonical,'probe_compile',capture)
    monkeypatch.setattr(diagnostics,'verify_checkpoint',lambda record:None)
    result=dict(checkpoint_layer_scalars=dict(sha256='actual scales'),
        execution=dict(value_cache=dict(GPU_MLP_capacity_bytes=0,closed=True,puts=32,takes=32)))
    base=SimpleNamespace(read=lambda path:result,write=lambda path,value:None)
    original=probe.canonical.pipeline
    local=SimpleNamespace(**{**vars(original.parent.local),'base':base,
        '_witness':lambda verifier,layer:witnesses.append((verifier,layer))})
    parent=SimpleNamespace(**{**vars(original.parent),'local':local})
    selected=SimpleNamespace(**{**vars(probe._pipeline),'parent':parent})
    execute=FunctionType(probe._run.__code__,{**probe._run.__globals__,'pipeline':selected},'run')
    path=probe.canonical.canonical.parent.base.ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    plan=dict(checkpoint_identity=dict(path=str(path)),source_sha256={},expected_checkpoint_layer_scalar_sha256='actual scales')
    execute(plan,Path('/tmp/not-executed'),'global')
    assert len(compiled)==1
    verifier,layer=witnesses[0]
    assert verifier is probe.canonical.canonical.verify and layer.func is probe.native_pack.GlobalLayer
    with pytest.raises(AssertionError,match='Unit-scale'):
        execute({**plan,'native_control_result':'old unit scale'},Path('/tmp/not-executed'),'global')


def test_actual_worker_keeps_canonical_materializer_provider_reset_and_symlink_path(tmp_path,monkeypatch):
    assert pipeline.rank_main.__code__ is pipeline.canonical.rank_main.__code__
    assert pipeline.rank_main.__globals__['materialize'] is pipeline.canonical.canonical.materialize
    assert pipeline.rank_main.__globals__['layers'].Stage is pipeline.native_pack.Stage
    assert pipeline.main.__globals__['rank_main'] is pipeline.rank_main
    assert pipeline.main.__globals__['validate_plan'] is pipeline.validate_plan
    target=tmp_path/'disk';target.mkdir();alias=tmp_path/'repo_results';alias.symlink_to(target,target_is_directory=True)
    plan=alias/'pilot.plan.json';plan.write_text('{}\n');output=tmp_path/'worker';calls=[]
    def controller(plan_path,output):
        assert plan_path==EXPECTED_ALIAS
        CALLS.append((plan_path,output))
    base=SimpleNamespace(controller=controller,EXPECTED_ALIAS=plan.absolute(),CALLS=calls)
    monkeypatch.setattr('sys.argv',['worker','--plan',str(plan),'--output',str(output)])
    execute=FunctionType(pipeline.main.__code__,{**pipeline.main.__globals__,'base':base},'main');execute()
    assert calls==[(plan.absolute(),output)] and plan.absolute()!=plan.resolve()


def test_successor_rejects_old_decoder_admission_and_noncanonical_baseline(monkeypatch):
    calls=[]
    monkeypatch.setattr(pipeline.canonical,'validate_plan',lambda plan:calls.append('canonical') or 'checked')
    monkeypatch.setattr(pipeline.native_pack,'validate_plan',lambda plan:calls.append('optimized'))
    evidence=dict(decoder=dict(all2_canonical_native_pack_decoder_jobs_closed=True,checkpoint_layer_scalar_sha256='actual scales'),
        baseline=dict(canonical_checkpoint_scale_rank_proofs=6))
    monkeypatch.setattr(pipeline.canonical.original.base,'read',lambda path:evidence[path])
    plan=dict(native_pack_decoder_admission=dict(path='decoder'),baseline_pipeline_pilot_acceptance=dict(path='baseline'),
        expected_checkpoint_layer_scalar_sha256='actual scales')
    assert pipeline.validate_plan(plan)=='checked' and calls==['canonical','optimized']
    evidence['decoder']['checkpoint_layer_scalar_sha256']='unit scales'
    with pytest.raises(AssertionError):pipeline.validate_plan(plan)
    evidence['decoder']['checkpoint_layer_scalar_sha256']='actual scales'
    evidence['baseline']['canonical_checkpoint_scale_rank_proofs']=0
    with pytest.raises(AssertionError):pipeline.validate_plan(plan)


def test_readout_requires_all_six_scalar_proofs_and_180_optimized_dispatch_scopes():
    plan,results=losses_fixture();plan['expected_checkpoint_layer_scalar_sha256']='actual scales'
    for rank in results:
        rank['checkpoint_layer_scalars']=dict(layers=60,all_checkpoint_scalar_bytes=True,sha256='actual scales')
        _,first,last=next(stage for stage in plan['token_stages'] if stage[0]==rank['rank'])
        for row in rank['rows']:
            for doc in row['documents']:
                doc['execution']['global_native_probability_parts_layers']=[i for i in range(first,last) if i%6==5]
    report=pipeline.validate_results(plan,results)
    assert report['canonical_checkpoint_scale_rank_proofs']==6 and report['native_global_forward_dispatch_scopes_checked']==180
    results[0]['checkpoint_layer_scalars']['sha256']='unit scales'
    with pytest.raises(AssertionError):pipeline.validate_results(plan,results)
    results[0]['checkpoint_layer_scalars']['sha256']='actual scales'
    results[1]['rows'][1]['documents'][2]['execution']['global_native_probability_parts_layers'].pop()
    with pytest.raises(AssertionError):pipeline.validate_results(plan,results)
