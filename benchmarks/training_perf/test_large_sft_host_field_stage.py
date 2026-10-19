from copy import deepcopy

import pytest

from benchmarks.training_perf import large_sft_host_field_stage as stage


def test_stage_binding_preserves_full_native_controls_and_original_cleanup():
    source=stage.source()
    assert source.count('with _lookahead_binding')==1
    assert 'with anchors.binding(debug=True)' in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)" in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert '_failure(torch,args.output,binding,error)' in source
    assert "report['host_field_lookahead']=lookahead" in source


def test_only_metadata_device_refresh_and_lookahead_change_is_admitted(monkeypatch):
    old=dict(schema='old',job_label='old',artifact_directory='/art/old',queue_directory='/q/old',
        checkpoint_identity=dict(stat=[1,2,3,4]),physical_gpu=3,selected_layer_indices=list(range(21,29)),
        GPU_cap_bytes=22*2**30,host_bound_GiB=64,worker_seconds=600,root_hash_debug=True,native_full_GPU_MLP=[24,25,26,27,28])
    refreshed=dict(stat=[9,2,3,4]);checked=[]
    monkeypatch.setattr(stage.base,'sha',lambda _: 'pinned')
    monkeypatch.setattr(stage.base,'read',lambda _:deepcopy(old))
    monkeypatch.setattr(stage.checkpoint,'identity',lambda _:refreshed)
    monkeypatch.setattr(stage.parent,'validate_settings',lambda plan:checked.append(plan))
    plan={**deepcopy(old),'schema':'new','job_label':'new','artifact_directory':'/art/new','queue_directory':'/q/new',
        'checkpoint_identity':refreshed,'host_field_control_plan':dict(path='/control',sha256='pinned')}
    assert stage.validate_settings(plan) is plan and checked==[plan]
    for key,value in (('GPU_cap_bytes',23*2**30),('worker_seconds',601),('host_bound_GiB',65),
        ('physical_gpu',2),('root_hash_debug',False),('native_full_GPU_MLP',[24,25]),('unexpected_recipe_change',True)):
        with pytest.raises(AssertionError):stage.validate_settings({**plan,key:value})
