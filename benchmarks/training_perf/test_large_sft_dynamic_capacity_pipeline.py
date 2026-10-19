from copy import deepcopy
import json

import pytest

from benchmarks.training_perf import large_sft_dynamic_capacity_pipeline as m


def test_original_worker_compute_wire_and_cleanup_are_inherited_with_only_runtime_stage_selected():
    assert m.Overlap.__init__.__code__ is m.parent.Overlap.__init__.__code__
    assert m.Overlap.__init__.__globals__['mixed'].Stage is m.candidate.Stage
    for name in ('execute','timed','collect','close'):assert getattr(m.Overlap,name) is getattr(m.parent.Overlap,name)
    assert m.make_execution.__globals__['training'].Overlap is m.Overlap
    assert m._worker.__code__ is m.parent._worker.__code__ and m._worker.__globals__['_make_execution'] is m.make_execution
    assert m.main.__globals__['validate_plan'] is m.validate_plan and m.main.__globals__['cleanup_ranks'].__globals__['__file__']==m.__file__
    assert m._readout.__globals__['_readout'].__globals__['validate_results'] is m.validate_results


def test_actual_plan_keeps_objective_guards_and_adds_measured_compile_stability(tmp_path,monkeypatch):
    def ref(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value));return dict(path=str(path),sha256=m.base.sha(path))
    control=dict(mode='pilot',updates=2,minimum_seconds=0,operation=dict(learning_rate=1e-5,gradient_clip=1.),cost=dict(worker_seconds=640),token_GPU_MLP=[4],stage_service_profile=True)
    plan={**control,'serialized_control_plan':ref('control.json',control),'receive_ahead_overlap':True,'source_sha256':{},
        'token_GPU_MLP':list(m.parent.parent.GPU_MLP),'job_label':'candidate','queue_directory':str(tmp_path/'jobs/candidate')}
    for key in ('mixed_decoder_admission','expandable_wire_admission','six_document_KV_admission'):
        plan[key]=ref(key+'.json',dict(admitted=True,source_sha256={},both_architectures_768_packet_and_120_LoRA_checks_passed=True,
            original_FP64_semantic_outlier_policy_unchanged=True,model_allocator_wire_progress_and_storage_admitted=True,all_actual_wire_buffers_expandable=True))
    proof=dict(admitted=True,source_sha256={},both_architectures_original_packets_LoRA_and_bounded_lifetimes_passed=True,
        all12_native_warm_scopes_and12_bounded_groups_closed=True,original_FP64_semantic_outlier_policy_unchanged=True,
        both_architectures7_shapes_warm_and_measured_stable=True)
    plan['bounded_decoder_admission']=ref('dynamic.json',proof)
    monkeypatch.setattr(m.parent.parent.parent,'validate_plan',lambda p:{**p,'_checkpoint_identity_verified':'verified'})
    monkeypatch.setitem(m.parent._parent_validate.__globals__,'programs',lambda p:None)
    assert m.validate_plan(plan)['_checkpoint_identity_verified']=='verified'
    with pytest.raises(AssertionError):m.validate_plan({**plan,'operation':dict(learning_rate=2e-5,gradient_clip=1.)})
    with pytest.raises(AssertionError):m.validate_plan({**plan,'skip_accuracy':True})
    plan['bounded_decoder_admission']=ref('failed.json',{**proof,'both_architectures7_shapes_warm_and_measured_stable':False})
    with pytest.raises(AssertionError):m.validate_plan(plan)


def test_warm_last_document_and_every_measured_record_require_the_same_seven_shapes():
    results=[]
    for rank in range(6):
        documents=[dict(document=doc,execution=dict(layers=[dict(index=6,value_cache=dict(dynamic_capacity_pack_variants=7,dynamic_capacity_loaded_pack_variants=7))])) for doc in range(6)]
        results.append(dict(rows=[dict(documents=deepcopy(documents)) for _ in range(3)]))
    assert not m.check_compilation(results)['measured_pack_compilation']
    changed=deepcopy(results);changed[2]['rows'][1]['documents'][0]['execution']['layers'][0]['value_cache']['dynamic_capacity_pack_variants']=8
    with pytest.raises(AssertionError):m.check_compilation(changed)
    changed=deepcopy(results);changed[2]['rows'][0]['documents'][5]['execution']['layers'][0]['value_cache']['dynamic_capacity_pack_variants']=6
    with pytest.raises(AssertionError):m.check_compilation(changed)
