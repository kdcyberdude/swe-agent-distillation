from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_embedding_rows_readout as reader


def fixture():
    lengths=[32140,32101,32212,32142,32078,32157]
    examples=[dict(input_ids=[0]*length) for length in lengths];examples[0]['input_ids'][:4531]=list(range(4531))
    plan=dict(physical_gpu=2,GPU_GiB=8,host_GiB=8,worker_seconds=120,source_sha256={'source':'pinned'},checkpoint_identity=dict(stat=[1,2,3,4],header_sha256='header'))
    original=262144*5376*2;retained=4531*5376*2+262144*8
    row=dict(original_vocab=262144,hidden=5376,selected_rows=4531,selected_scaled_embedding_words_exact=4531*5376,original_parameter_object_released=True,
        original_weight_bytes=original,retained_weight_and_map_bytes=retained,freed_logical_bytes=original-retained,measured_requested_byte_decrease_after_CUDA_join=original-retained,
        unknown_ID_maps_to_native_invalid_index=True,full_head_retained_on_last_stage_required=True,training_objective_or_arithmetic_changed=False,actual_model_memory_qualified=False,MFU_qualified=False)
    result=dict(passed=True,physical_gpu=2,source_sha256=plan['source_sha256'],MFU_qualified=False,training_quality_qualified=False,actual_model_memory_qualified=False,
        actual_SFT_FLOPs_credited=0,frozen_rows=row,checkpoint=plan['checkpoint_identity'],peak_GPU_reserved_bytes=3*2**30,peak_host_RSS_bytes=4*2**30,seconds=20,native_embedding_class='native.ScaledEmbedding')
    return plan,result,dict(examples=examples,global_target_tokens=2027)


def test_word_count_release_and_resource_failures_cannot_admit_rows():
    plan,result,inputs=fixture();assert reader.validate_report(plan,result,inputs)==result['frozen_rows']
    for key,value in [('selected_rows',4532),('selected_scaled_embedding_words_exact',4531*5376-1),('measured_requested_byte_decrease_after_CUDA_join',0),('original_parameter_object_released',False),('training_objective_or_arithmetic_changed',True)]:
        changed=deepcopy(result);changed['frozen_rows'][key]=value
        with pytest.raises(AssertionError):reader.validate_report(plan,changed,inputs)
    for key,value in [('physical_gpu',6),('peak_GPU_reserved_bytes',9*2**30),('peak_host_RSS_bytes',9*2**30),('source_sha256',{})]:
        with pytest.raises(AssertionError):reader.validate_report(plan,{**result,key:value},inputs)


def test_component_words_do_not_establish_model_fit_head_or_training_quality():
    plan,result,inputs=fixture()
    for key,value in [('actual_SFT_FLOPs_credited',1),('MFU_qualified',True),('training_quality_qualified',True),('actual_model_memory_qualified',True)]:
        with pytest.raises(AssertionError):reader.validate_report(plan,{**result,key:value},inputs)
    for key,value in [('GPU_GiB',9),('host_GiB',9),('worker_seconds',121)]:
        with pytest.raises(AssertionError):reader.validate_report({**plan,key:value},result,inputs)
