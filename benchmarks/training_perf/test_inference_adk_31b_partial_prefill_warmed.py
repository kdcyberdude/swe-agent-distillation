from types import SimpleNamespace as S

import pytest

import inference_adk_31b_partial_prefill_warmed as driver


def test_launch_adds_only_warmup_to_passing_policy(monkeypatch):
    def configure(benchmark,*args):benchmark.normalize=lambda config,prepared=None:dict(config)
    monkeypatch.setattr(driver,'CONFIGURE',configure)
    benchmark=S();driver.configure(benchmark,{},None)
    assert benchmark.normalize(dict(minutes=10,context_length=32768))==dict(minutes=10,context_length=32768,measurement_warmup_seconds=300)


def test_native_failure_restores_private_hooks(monkeypatch):
    original=driver.BASE.configure,driver.BASE.screen,driver.warmed.pairs.retained_numerics
    monkeypatch.setattr(driver,'retained',lambda spec:dict(passed=True))
    monkeypatch.setattr(driver,'run_with_quality_counter_budget',lambda call:call())
    def failed(*args):
        assert driver.BASE.configure is driver.configure and driver.BASE.screen is driver.screen
        raise ValueError('native failure')
    monkeypatch.setattr(driver.BASE,'run',failed)
    with pytest.raises(ValueError,match='native failure'):driver.run(None,{})
    assert (driver.BASE.configure,driver.BASE.screen,driver.warmed.pairs.retained_numerics)==original


def test_actor_failure_still_drains_and_disables_CPU_feedback(monkeypatch,tmp_path):
    events=[];original=driver.BASE.campaign;clock=object()
    monkeypatch.setattr(driver.candidate,'witness',lambda *args:None)
    monkeypatch.setattr(driver.candidate.parent.parent,'witness',lambda *args:None)
    def feedback(post,port,enabled):events.append(enabled);return []
    monkeypatch.setattr(driver.candidate.parent.parent.parent,'feedback',feedback)
    def failed(*args,**kwargs):
        assert kwargs['clock'] is clock
        raise ValueError('actors')
    monkeypatch.setattr(driver.warmed,'campaign',failed)
    monkeypatch.setattr(driver,'SCREEN',lambda selected,config,directory,worker,*,clock,spec:
        driver.BASE.campaign(selected,config,directory,worker,clock=clock))
    with pytest.raises(ValueError,match='actors'):driver.screen(None,dict(port=1),tmp_path,None,clock=clock,spec={})
    assert events==[True,False] and driver.BASE.campaign is original


def test_native_window_keeps_900_seconds_and_original_observer_clock(monkeypatch,tmp_path):
    observer=object();seen=[]
    monkeypatch.setattr(driver.candidate,'witness',lambda *args:None)
    monkeypatch.setattr(driver.candidate.parent.parent,'witness',lambda *args:None)
    monkeypatch.setattr(driver.candidate.parent.parent.parent,'feedback',lambda *args:[])
    def campaign(*args,**kwargs):
        assert kwargs['clock'] is observer;seen.append('actors')
        return dict(measured_minutes=16,campaign_start_monotonic=100.,measured_start_monotonic=400.,
            measured_end_monotonic=1000.,native_measured_seconds=600.)
    monkeypatch.setattr(driver.warmed,'campaign',campaign)
    monkeypatch.setattr(driver,'SCREEN',lambda selected,config,directory,worker,*,clock,spec:
        driver.BASE.campaign(selected,config,directory,worker,clock=clock))
    result=driver.screen(None,dict(port=1),tmp_path,None,clock=observer,spec={})
    assert seen==['actors'] and result['measured_minutes']==15 and result['canary_and_native_minutes']==16
    assert result['measured_start_monotonic']==400 and result['native_measured_seconds']==600


@pytest.mark.parametrize('change',['none','helper','image'])
def test_retained_numerics_cannot_authorize_changed_helper_or_image(tmp_path,change):
    import hashlib,json
    module=tmp_path/'worker.py';module.write_text('retained helper')
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    old=dict(value_columns_bundle_sha256={module.name:digest(module)},overrides=dict(port=1),image='pinned_image')
    previous=tmp_path/'previous.json';previous.write_text(json.dumps(old))
    proof=tmp_path/'proof.json';proof.write_text(json.dumps(dict(short_partial_prefill_native_qualified=True,
        cross_configuration_frozen_passed=True,discarded_draft_work=dict(qualified=True),
        frozen_histories=dict(qualified=True,geometry_proof=dict(actual_two_by_five_batches=1)),run='retained_run')))
    spec=old|dict(overrides=dict(port=2),scheduler_module=str(module),retained_partial_prefill_audit=str(proof),
        retained_partial_prefill_audit_sha256=digest(proof),retained_partial_prefill_spec=str(previous),
        retained_partial_prefill_spec_sha256=digest(previous))
    if change=='helper':module.write_text('different helper')
    if change=='image':spec['image']='different_image'
    if change=='none':assert driver.retained(spec)['numerical_evidence_qualified']
    else:
        with pytest.raises(AssertionError):driver.retained(spec)
