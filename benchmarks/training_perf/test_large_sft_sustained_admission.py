"""Mocked CPU admission proves controller is unreachable on failed evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import large_sft_sustained_admission as gate


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    policy=tmp_path/'cost-policy.json'
    policy.write_text(json.dumps(dict(declared_before_candidate_pilot_outcome_review=True,
        automatic_dispatch_review_trigger=dict(maximum_local_parameter_RMS_relative_difference=.02))))
    monkeypatch.setattr(gate,'COST_POLICY',policy)
    monkeypatch.setattr(gate,'COST_POLICY_SHA',gate.original.sha(policy))
    job=tmp_path/'sustained-job';job.mkdir();(job/'sources').mkdir()
    native_job=tmp_path/gate.recovery.LABEL;native_job.mkdir()
    candidate_job=tmp_path/'explicit-actual-pilot-name';candidate_job.mkdir();(candidate_job/'sources').mkdir()
    write=lambda path,data:Path(path).write_text(json.dumps(data))
    operation=dict(optimizer_steps=4,minimum_training_seconds=600,learning_rate=1e-5,gradient_clip=1.0)
    common=dict(attention='joined_pack',checkpoint_identity={'header':'same'},inputs='/same/input',GPU_UUIDs=[str(i) for i in range(6)])
    pilot={**common,'plan_path':str(tmp_path/'actual-pilot-plan.json'),'operation':{**operation,'optimizer_steps':3,'minimum_training_seconds':0}}
    payload=json.dumps(pilot);digest=gate.original.hashlib.sha256(payload.encode()).hexdigest()
    (candidate_job/'sources'/digest).write_text(payload)
    gradients=[[{'parameters':[{'name':str(i),'rms':1.0} for i in range(220)]} for _ in range(3)] for _ in range(6)]
    native={'gradients':copy.deepcopy(gradients)}
    candidate={'plan':pilot,'source_sha256':{pilot['plan_path']:digest},'gradients':gradients}
    quality={'short_endpoint_passed':True,'matched_identity_verified':True,
             'raw_gradient_diagnostics':{'largest_rms_relative_differences':[{'rms_relative_difference':.01} for _ in range(24)]}}
    pins={}
    for path in gate.required_paths():
        sha=gate.original.sha(path);pins[str(path)]=sha;(job/'sources'/sha).write_bytes(path.read_bytes())
    provider=tmp_path/'runtime-provider.py';provider.write_text('# frozen fixture provider\n')
    provider_sha=gate.original.sha(provider);pins[str(provider)]=provider_sha
    (job/'sources'/provider_sha).write_bytes(provider.read_bytes())
    candidate['source_sha256'][str(provider)]=provider_sha
    plan_path=tmp_path/'sustained-plan.json'
    plan={**common,'mode':'sustained','plan_path':str(plan_path),'queue_directory':str(job),'job_label':job.name,
          'operation':operation,'source_sha256':dict(pins),'quality_admission':{
              'native_job':str(native_job),'candidate_job':str(candidate_job),
              'candidate_plan_sha256':digest,'source_sha256':dict(pins)}}
    receipt={'label':candidate_job.name,'exit_code':0,'finished_utc':'2026-10-13T00:00:00Z'}
    calls=[]
    monkeypatch.setattr(gate.recovery,'load_native',lambda path:(calls.append('native') or native))
    monkeypatch.setattr(gate.original,'load_job',lambda path,attention:(calls.append('candidate') or candidate))
    monkeypatch.setattr(gate.quality,'compare',lambda a,b:(calls.append('compare') or quality))
    monkeypatch.setattr(gate.runner,'controller',lambda path,output:(calls.append(('controller',path,output)) or 'entered'))
    def sync():
        write(plan_path,plan)
        manifest={'label':job.name,'gpus':list(range(6)),'source_sha256':{**pins,str(plan_path):gate.original.sha(plan_path)}}
        write(job/'job.json',manifest)
        write(job/'launch.json',{'gpus':list(range(6)),'source_sha256':manifest['source_sha256'],'job_sha256':gate.original.sha(job/'job.json')})
        write(candidate_job/'receipt.json',receipt)
    sync()
    return SimpleNamespace(job=job,plan=plan,path=plan_path,output=job/'worker',candidate=candidate,native=native,
                           quality=quality,receipt=receipt,calls=calls,sync=sync,pins=pins)


def fail(fixture):
    with pytest.raises(ValueError,match='before sustained CUDA'):
        gate.admit(fixture.path,fixture.output)
    assert not any(isinstance(call,tuple) and call[0]=='controller' for call in fixture.calls)
    assert not fixture.output.exists()
    return json.loads((fixture.job/'quality-admission.json').read_text())


def test_clean_admission_calls_unchanged_controller_and_keeps_worker_absent(fixture):
    assert gate.admit(fixture.path,fixture.output)=='entered'
    report=json.loads((fixture.job/'quality-admission.json').read_text())
    assert report['passed'] and report['gradient_review']['review_trigger']==.02
    assert fixture.calls[-1]==('controller',fixture.path,fixture.output)
    assert not fixture.output.exists()


def test_candidate_not_successfully_closed_fails_before_readers(fixture):
    fixture.receipt['exit_code']=1;fixture.sync()
    result=fail(fixture)
    assert not result['passed'] and not fixture.calls


def test_changed_source_pin_fails_before_readers(fixture):
    fixture.plan['quality_admission']['source_sha256'][str(Path(gate.quality.__file__).resolve())]='0'*64
    fixture.sync()
    result=fail(fixture)
    assert 'pin mismatch' in result['error'] and not fixture.calls


def test_wrong_candidate_plan_sha_fails_before_comparison(fixture):
    fixture.plan['quality_admission']['candidate_plan_sha256']='0'*64;fixture.sync()
    result=fail(fixture)
    assert 'plan/variant identity' in result['error'] and 'compare' not in fixture.calls


def test_original_quality_failure_retains_report_without_controller(fixture):
    fixture.quality['short_endpoint_passed']=False
    result=fail(fixture)
    assert result['quality_report']==fixture.quality and not result['passed']


def test_raw_rms_review_trigger_is_separate_and_fails_closed(fixture):
    fixture.quality['raw_gradient_diagnostics']['largest_rms_relative_differences'][0]['rms_relative_difference']=.02001
    result=fail(fixture)
    assert result['quality_report']['short_endpoint_passed']
    assert result['gradient_review']['review_required'] and not result['passed']


def add_cost_review(fixture, **changes):
    fixture.quality['raw_gradient_diagnostics']['largest_rms_relative_differences'][0]['rms_relative_difference']=.0243
    admission=fixture.plan['quality_admission']
    review=dict(schema='large_sft_raw_gradient_cost_review_v1',
        native_job=admission['native_job'], candidate_job=admission['candidate_job'],
        candidate_plan_sha256=admission['candidate_plan_sha256'],
        sustained_job_label=fixture.plan['job_label'],
        quality_comparison_sha256=gate.comparison_digest(fixture.quality),
        maximum_local_RMS_relative_difference=.0243, original_quality_gates_unchanged=True,
        admit_one_sustained_run=True, rationale='Exact pilot outliers inspected; bounded sustained measurement justified.')
    review.update(changes)
    path=fixture.job.parent/'raw-gradient-cost-review.json';path.write_text(json.dumps(review))
    digest=gate.original.sha(path)
    fixture.pins[str(path)]=fixture.plan['source_sha256'][str(path)]=digest
    (fixture.job/'sources'/digest).write_bytes(path.read_bytes())
    admission['cost_review']=dict(path=str(path),sha256=digest)
    fixture.sync()


def test_reviewed_outliers_admit_only_exact_pilot_and_sustained_job(fixture):
    add_cost_review(fixture)
    assert gate.admit(fixture.path,fixture.output)=='entered'
    report=json.loads((fixture.job/'quality-admission.json').read_text())
    assert report['passed'] and report['gradient_review']['review_required']
    assert report['raw_gradient_cost_review']['review']['maximum_local_RMS_relative_difference']==.0243


@pytest.mark.parametrize('changes', [
    dict(quality_comparison_sha256='0'*64), dict(candidate_plan_sha256='0'*64),
    dict(sustained_job_label='different-run'), dict(maximum_local_RMS_relative_difference=.02),
])
def test_cost_review_cannot_transfer_to_changed_evidence(fixture,changes):
    add_cost_review(fixture,**changes)
    result=fail(fixture)
    assert 'does not match exact pilot' in result['error']


def test_cost_review_requires_archived_pin(fixture):
    add_cost_review(fixture)
    evidence=fixture.plan['quality_admission']['cost_review']
    (fixture.job/'sources'/evidence['sha256']).unlink()
    assert 'error' in fail(fixture)


def test_cost_review_never_overrides_original_quality_failure(fixture):
    fixture.quality['short_endpoint_passed']=False
    add_cost_review(fixture)
    result=fail(fixture)
    assert not result['quality_report']['short_endpoint_passed']
    assert result['raw_gradient_cost_review'] is None


def test_missing_raw_diagnostics_fails_even_with_quality_pass(fixture):
    fixture.candidate['gradients'][0].pop()
    result=fail(fixture)
    assert result['quality_report']['short_endpoint_passed']
    assert 'raw local-gradient' in result['error'] and not result['passed']


def test_cost_policy_unpinned_fails_before_readers(fixture):
    fixture.plan['quality_admission']['source_sha256'].pop(str(gate.COST_POLICY))
    fixture.sync()
    result=fail(fixture)
    assert 'pin mismatch' in result['error'] and not fixture.calls


def test_changed_candidate_provider_pin_cannot_reuse_old_quality(fixture):
    provider=next(name for name in fixture.candidate['source_sha256'] if name.endswith('runtime-provider.py'))
    fixture.candidate['source_sha256'][provider]='0'*64
    result=fail(fixture)
    assert 'runtime Python source differs' in result['error']
    assert 'compare' not in fixture.calls


def test_new_native_failed_closure_cannot_use_legacy_recovery(fixture,monkeypatch):
    native_job=fixture.job.parent/'new-success-required-native';native_job.mkdir()
    (native_job/'receipt.json').write_text(json.dumps({'exit_code':1}))
    fixture.plan['quality_admission'].update(native_job=str(native_job),native_plan_sha256='0'*64)
    fixture.sync()
    def load_job(path,attention):
        assert attention=='native' and Path(path)==native_job
        fixture.calls.append('new-native')
        if json.loads((native_job/'receipt.json').read_text())['exit_code']!=0:
            raise ValueError('Successfully closed queue job required')
    monkeypatch.setattr(gate.original,'load_job',load_job)
    result=fail(fixture)
    assert 'Successfully closed' in result['error']
    assert fixture.calls==['new-native']


def test_new_native_changed_plan_pin_fails_before_candidate(fixture,monkeypatch):
    native_job=fixture.job.parent/'new-native-control';native_job.mkdir();(native_job/'sources').mkdir()
    native=copy.deepcopy(fixture.candidate)
    native['plan']['attention']='native'
    payload=json.dumps(native['plan']);digest=gate.original.hashlib.sha256(payload.encode()).hexdigest()
    native['source_sha256'][native['plan']['plan_path']]=digest
    (native_job/'sources'/digest).write_text(payload)
    fixture.plan['quality_admission'].update(native_job=str(native_job),native_plan_sha256='0'*64)
    fixture.sync()
    monkeypatch.setattr(gate.original,'load_job',lambda *args:(fixture.calls.append('new-native') or native))
    result=fail(fixture)
    assert 'successful native plan identity' in result['error']
    assert fixture.calls==['new-native']


def test_new_native_v4_and_explicit_fp16_variant_pass_structure(fixture,monkeypatch):
    native_job=fixture.job.parent/'sft15-native-pilot3-quality-v4'
    native_job.mkdir();(native_job/'sources').mkdir()
    fixture.plan['attention']=fixture.candidate['plan']['attention']='fused_fp16_forward256'
    candidate_payload=json.dumps(fixture.candidate['plan'])
    candidate_digest=gate.original.hashlib.sha256(candidate_payload.encode()).hexdigest()
    candidate_job=Path(fixture.plan['quality_admission']['candidate_job'])
    (candidate_job/'sources'/candidate_digest).write_text(candidate_payload)
    fixture.candidate['source_sha256'][fixture.candidate['plan']['plan_path']]=candidate_digest
    native=copy.deepcopy(fixture.candidate)
    native['plan'].update(attention='native',plan_path=str(fixture.job.parent/'native-v4.plan.json'))
    native_payload=json.dumps(native['plan']);native_digest=gate.original.hashlib.sha256(native_payload.encode()).hexdigest()
    (native_job/'sources'/native_digest).write_text(native_payload)
    native['source_sha256'][native['plan']['plan_path']]=native_digest
    fixture.plan['quality_admission'].update(native_job=str(native_job),native_plan_sha256=native_digest,
                                            candidate_plan_sha256=candidate_digest)
    fixture.sync()
    def load_job(path,attention):
        fixture.calls.append(('load_job',Path(path).name,attention))
        return native if attention=='native' else fixture.candidate
    monkeypatch.setattr(gate.original,'load_job',load_job)
    assert gate.admit(fixture.path,fixture.output)=='entered'
    assert 'native' not in fixture.calls  # Legacy recovery was not called.
    assert ('load_job',native_job.name,'native') in fixture.calls
    assert ('load_job',candidate_job.name,'fused_fp16_forward256') in fixture.calls
    assert fixture.calls[-1]==('controller',fixture.path,fixture.output)
    assert not fixture.output.exists()
