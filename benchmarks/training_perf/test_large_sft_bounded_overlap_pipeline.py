from copy import deepcopy
import inspect
import json

import pytest

from benchmarks.training_perf import large_sft_bounded_overlap_pipeline as m


def test_training_math_wire_cleanup_and_validator_change_only_the_stage_factory_and_admission():
    assert m.Overlap.__init__.__code__ is m.parent.training.Overlap.__init__.__code__
    assert m.Overlap.__init__.__globals__['mixed'].Stage is m.candidate.Stage
    assert m.Overlap.__init__.__globals__['wire'] is m.parent.training.wire
    for name in ('execute','timed','collect','close'):assert getattr(m.Overlap,name) is getattr(m.parent.training.Overlap,name)
    assert m._worker.__code__ is m.parent._worker.__code__ and m._worker.__globals__['_make_execution'] is m.make_execution
    assert m.make_execution.__globals__['training'].Overlap is m.Overlap
    assert m.validator_source().replace(m.AFTER,m.BEFORE,1)==inspect.getsource(m.parent.validate_plan)
    assert m.main.__globals__['validate_plan'] is m.validate_plan and m.main.__globals__['cleanup_ranks'].__globals__['__file__']==m.__file__


def test_plan_preserves_objective_and_requires_both_bounded_decoder_architectures(tmp_path,monkeypatch):
    def ref(name,value):
        path=tmp_path/name;path.write_text(json.dumps(value));return dict(path=str(path),sha256=m.base.sha(path))
    control=dict(mode='pilot',updates=2,minimum_seconds=0,operation=dict(learning_rate=1e-5,gradient_clip=1.),cost=dict(worker_seconds=640),token_GPU_MLP=[4],stage_service_profile=True)
    plan={**control,'serialized_control_plan':ref('control.json',control),'receive_ahead_overlap':True,'source_sha256':{},
        'token_GPU_MLP':list(m.parent.GPU_MLP),'job_label':'candidate','queue_directory':str(tmp_path/'jobs/candidate')}
    for key in ('mixed_decoder_admission','expandable_wire_admission','six_document_KV_admission'):
        plan[key]=ref(key+'.json',dict(admitted=True,source_sha256={},both_architectures_768_packet_and_120_LoRA_checks_passed=True,
            original_FP64_semantic_outlier_policy_unchanged=True,model_allocator_wire_progress_and_storage_admitted=True,all_actual_wire_buffers_expandable=True))
    proof=dict(admitted=True,source_sha256={},both_architectures_original_packets_LoRA_and_bounded_lifetimes_passed=True,
        all12_native_warm_scopes_and12_bounded_groups_closed=True,original_FP64_semantic_outlier_policy_unchanged=True)
    plan['bounded_decoder_admission']=ref('bounded.json',proof)
    monkeypatch.setattr(m.parent.parent,'validate_plan',lambda p:{**p,'_checkpoint_identity_verified':'verified'})
    monkeypatch.setitem(m._parent_validate.__globals__,'programs',lambda p:None)
    assert m.validate_plan(plan)['_checkpoint_identity_verified']=='verified'
    with pytest.raises(AssertionError):m.validate_plan({**plan,'operation':dict(learning_rate=2e-5,gradient_clip=1.)})
    with pytest.raises(AssertionError):m.validate_plan({**plan,'skip_accuracy':True})
    plan['bounded_decoder_admission']=ref('failed.json',{**proof,'all12_native_warm_scopes_and12_bounded_groups_closed':False})
    with pytest.raises(AssertionError):m.validate_plan(plan)


def test_all_warm_capacities_remain_identical_and_every_measured_group_closes():
    bounds={rank:(first,last) for rank,first,last in ((2,0,9),(0,9,20),(3,20,29),(1,29,41),(4,41,48),(5,48,60))}
    results=[]
    for rank in range(6):
        rows=[]
        for repetition in range(3):
            documents=[]
            for doc,total in enumerate(m.parent.training.mixed.memory.TOTALS):
                capacities={str(s):dict(values=(n:=min(1024,total-s)*48384),shape=[n],native_escaped_blocks=0,
                    capacity=m.candidate.cache.bounded.warm_capacity(0,n//128)) for s in range(0,total,1024)}
                proof=dict(native_warm_learning=repetition==0,record_encodes=32,record_decodes=32,overflow_checks=0 if repetition==0 else 1,
                    passed_before_first_decode=repetition>0,all_groups_and_flags_released=True)
                first,last=bounds[rank]
                layers=[dict(index=index,value_cache=dict(bounded_lossless_codec=proof,warm_record_capacities=capacities))
                    for index in m.parent.GPU_MLP if first<=index<last]
                documents.append(dict(document=doc,execution=dict(layers=layers)))
            rows.append(dict(documents=documents))
        results.append(dict(rows=rows))
    assert m.check_bounded_results(results)['bounded_measured_groups_checked_and_closed']==324
    changed=deepcopy(results);changed[5]['rows'][2]['documents'][0]['execution']['layers'][0]['value_cache']['warm_record_capacities']['0']['capacity']+=1
    with pytest.raises(AssertionError):m.check_bounded_results(changed)
