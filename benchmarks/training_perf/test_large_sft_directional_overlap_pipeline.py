import inspect
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_directional_overlap_pipeline as m


def test_original_training_math_and_validation_are_preserved_with_only_the_wire_factory_changed():
    assert m.Overlap.__init__.__code__ is m.parent.training.Overlap.__init__.__code__
    assert m.Overlap.__init__.__globals__['wire'] is m.transport
    for method in ('execute','timed','collect'):assert getattr(m.Overlap,method) is getattr(m.parent.training.Overlap,method)
    assert m._worker.__code__ is m.parent._worker.__code__ and m._worker.__globals__['_make_execution'] is m.make_execution
    assert m.validator_source().replace(m.AFTER,m.BEFORE,1)==inspect.getsource(m.parent.validate_plan)
    assert m.main.__globals__['validate_plan'] is m.validate_plan
    assert m.main.__globals__['cleanup_ranks'].__globals__['__file__']==m.__file__


def test_live_group_proof_is_retained_and_original_cleanup_precedes_wire_group_cleanup(monkeypatch):
    events=[];proof=dict(wire_groups_closed=False)
    execution=m.Overlap.__new__(m.Overlap)
    def close_wire():events.append('wire');proof['wire_groups_closed']=True
    execution.runtime=SimpleNamespace(dist=SimpleNamespace(proof=proof),close=close_wire)
    monkeypatch.setattr(m,'_make',lambda scope:execution)
    report={};assert m.make_execution(dict(report=report)) is execution and report['directional_wire_groups'] is proof
    cleanup=dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
    monkeypatch.setattr(m.parent.training.Overlap,'close',lambda self:events.append('original') or cleanup)
    assert execution.close() is cleanup and events==['original','wire'] and report['directional_wire_groups']['wire_groups_closed']


def test_actual_candidate_plan_retains_all_objective_guards_and_requires_directional_GPU_admission(tmp_path,monkeypatch):
    def ref(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value));return dict(path=str(path),sha256=m.base.sha(path))
    control=dict(mode='pilot',updates=2,minimum_seconds=0,operation=dict(learning_rate=1e-5,gradient_clip=1.),cost=dict(worker_seconds=640),
        token_GPU_MLP=[4],stage_service_profile=True)
    plan={**control,'serialized_control_plan':ref('control.json',control),'receive_ahead_overlap':True,'source_sha256':{},
        'token_GPU_MLP':list(m.parent.GPU_MLP),'job_label':'candidate','queue_directory':str(tmp_path/'jobs/candidate')}
    for key in ('mixed_decoder_admission','expandable_wire_admission','six_document_KV_admission'):
        plan[key]=ref(key+'.json',dict(admitted=True,source_sha256={},both_architectures_768_packet_and_120_LoRA_checks_passed=True,
            original_FP64_semantic_outlier_policy_unchanged=True,model_allocator_wire_progress_and_storage_admitted=True,all_actual_wire_buffers_expandable=True))
    admission=dict(admitted=True,all_actual_wire_buffers_expandable=True,total_packet_checks=3840,source_sha256={},
        original_world_AVG_4096_before_after_exact_all_six_ranks=True,wire_group_options_and_cleanup_verified=True,
        actual_twenty_wire_communicator_inits_with_one_P2P_channel=True,actual_twenty_two_rank_communicators_destroyed=True,
        directional_wire_groups=dict(phases=['F','B'],min_ctas=1,max_ctas=1,original_world_group_unchanged=True))
    plan['directional_wire_admission']=ref('directional.json',admission)
    monkeypatch.setattr(m.parent.parent,'validate_plan',lambda value:{**value,'_checkpoint_identity_verified':'verified'})
    monkeypatch.setitem(m._parent_validate.__globals__,'programs',lambda value:None)
    assert m.validate_plan(plan)['_checkpoint_identity_verified']=='verified'
    with pytest.raises(AssertionError):m.validate_plan({**plan,'operation':dict(learning_rate=2e-5,gradient_clip=1.)})
    with pytest.raises(AssertionError):m.validate_plan({**plan,'skip_semantic_gate':True})
    plan['directional_wire_admission']=ref('rejected.json',{**admission,'original_world_AVG_4096_before_after_exact_all_six_ranks':False})
    with pytest.raises(AssertionError):m.validate_plan(plan)
