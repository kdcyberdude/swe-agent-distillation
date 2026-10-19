"""Coverage, closure and provenance failures must prevent proof admission."""
from copy import deepcopy
import json

import pytest

from benchmarks.training_perf import large_sft_local_range_qualification_readout as reader


def decoder(card=2):
    plan=dict(physical_gpu=card,source_sha256={},expected_checkpoint_layer_scalar_sha256='checkpoint',local_range_forward_operation={'path':'operation','sha256':'operation'})
    names=[f'layer{layer}.{projection}.lora_{side}' for layer in range(3) for projection in ('q','v') for side in ('A','B')]
    checks=[dict(attempt=attempt,document=doc,phase=phase,start=start,end=min(start+1024,total),finite=True,
        **{'all_output_bytes' if phase=='forward' else 'all_input_gradient_bytes':True})
        for attempt in range(2) for doc,total in enumerate((32212,32101,32212))
        for phase in ('forward','backward') for start in range(0,total,1024)]
    attempts=[]
    for attempt in range(2):
        layers=[dict(index=layer,native_QKV_lookahead=dict(base_debug_native_checks=93 if attempt==0 else 0,
            prepares=31,base_captures=93,base_hits=93,extra_root_events_joined=True,fresh_base_outputs=3),
            value_cache=dict(closed=True,lossless_GPU_MLP=layer==1,GPU_MLP_encoded_remaining_bytes=0,GPU_MLP_encoded_remaining_blocks=0)) for layer in range(3)]
        attempts.append(dict(attempt=attempt,all_separate_document_gradients_exact=True,
            LoRA_parameter_checks=[dict(document=doc,name=name,all_gradient_bytes=True,finite=True) for doc in range(3) for name in names],
            shared_pool_ownership={str(layer):dict(peak_live_slots=40,acquires=96*(attempt+1),retirements=96*(attempt+1),all_slots_released=True) for layer in range(3)},
            documents=[dict(document=doc,execution=dict(host_mutation_guard='document/generation/committed-slot-version',layers=deepcopy(layers))) for doc in range(3)]))
    report=dict(schema='large_sft_local_range_decoder_rolling_v1',complete=True,passed=True,physical_gpu=card,source_sha256={},
        owned_methods_restored=True,streams_joined=True,two_document_stage_bindings_restored=True,
        arithmetic_correspondence_only=True,attention_backward_changed=False,
        reference_attention='unchanged_centered_full_document_forward_and_original_native_VJP',
        local_range_binding=dict(created=9,restored=True,failed=False),full_centered_reference_binding=dict(created=6,restored_cores=6,restored=True),
        local_range_operation=plan['local_range_forward_operation'],allocator_cap_bytes=(22 if card==2 else 28)*2**30,
        peak_GPU_allocated_bytes=19*2**30,peak_GPU_reserved_bytes=20*2**30,
        checkpoint_layer_scalars=dict(layers=60,values=[.5]*60,all_checkpoint_scalar_bytes=True,sha256='checkpoint'),
        document_fixture_indices=[2,1],document_tokens=[32212,32101],logical_document_fixture_indices=[2,1,2],
        three_logical_visits_with_live_other_document_reset=True,shared_pool_count=3,checks=checks,attempts=attempts,
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False)
    return report,plan


@pytest.mark.parametrize('card',[2,5])
def test_complete_decoder_coverage_at_original_caps(card):
    report,plan=decoder(card);result=reader.stage(report,plan)
    assert result['packet_checks']==384 and result['LoRA_checks']==72


@pytest.mark.parametrize('change',['duplicate','tail'])
def test_passed_boolean_cannot_replace_exact_packet_identity(change):
    report,plan=decoder()
    if change=='duplicate':report['checks'][0]=deepcopy(report['checks'][1])
    else:report['checks'][-1]['end']+=1
    with pytest.raises(AssertionError):reader.stage(report,plan)


def test_duplicate_gradient_check_cannot_hide_missing_parameter():
    report,plan=decoder();checks=report['attempts'][0]['LoRA_parameter_checks'];checks[0]=deepcopy(checks[1])
    with pytest.raises(AssertionError):reader.stage(report,plan)


def test_queue_memory_headroom_does_not_raise_torch_cap():
    report,plan=decoder();report['peak_GPU_reserved_bytes']=22*2**30+1
    with pytest.raises(AssertionError):reader.stage(report,plan)


def test_reference_callbacks_must_all_be_restored():
    report,plan=decoder();report['full_centered_reference_binding']['restored_cores']-=1
    with pytest.raises(AssertionError):reader.stage(report,plan)


def test_finished_document_does_not_imply_all_shared_slots_released():
    report,plan=decoder();report['attempts'][-1]['shared_pool_ownership']['2']['all_slots_released']=False
    with pytest.raises(AssertionError):reader.stage(report,plan)


def packet_fixture(rank):
    gpus=[2,0,3,1,4,5];stage=gpus.index(rank);lengths=[32140,32101,32212,32142,32078,32157];program=[]
    for phase in ('F','B'):
        for doc,total in enumerate(lengths):
            for chunk in range(32):
                incoming=(phase=='F' and stage>0) or (phase=='B' and stage<5)
                outgoing=(phase=='F' and stage<5) or (phase=='B' and stage>0)
                program.append(dict(kind='compute',document=doc,start=chunk*1024,end=min(chunk*1024+1024,total),
                    input_slot=0 if incoming else None,input_message=len(program) if incoming else None))
                if outgoing:program.append(dict(kind='send'))
    compiled=dict(gpus=gpus,programs=[program]*6,input_slots=[2]*6,output_slots=[3]*6,packet_capacity_bytes=1024*5376*2)
    checks=[dict(cycle=cycle,message=row['input_message'],document=row['document'],start=row['start'],end=row['end'],different_coordinates=0)
        for cycle in range(2) for row in program if row['kind']=='compute' and row['input_slot'] is not None]
    attempts=[dict(passes=cycle,computes=384*cycle,receives=len(checks)//2*cycle,sends=sum(row['kind']=='send' for row in program)*cycle,
        all_logical_owners_closed=True,all_requests_joined_to_current_stream=True,pending_send_reuses=1,
        host_relay=dict(policy='relay',progress_workers_closed=True,only_CPU_byte_tensors_submitted_to_Gloo=True,
            original_default_NCCL_world_preserved=True,pinned_host_bytes=5*compiled['packet_capacity_bytes'])) for cycle in (1,2)]
    plan=dict(source_sha256={},allocator_configuration='expandable',GPU_cap_bytes=6*2**30,rank_host_cap_bytes=2*2**30,host_relay_policy='relay')
    report=dict(rank=rank,device_index=rank,stage=stage,passed=True,all_packet_bits_exact=True,all_requests_completed=True,source_sha256={},
        TORCH_NCCL_BLOCKING_WAIT='0',checks=checks,expandable_wire_buffers=dict(all_actual_buffers_expandable=True,configuration='expandable',input_buffers=2,output_buffers=3),
        peak_GPU_allocated_bytes=2**30,peak_GPU_reserved_bytes=2**30,peak_host_RSS_bytes=2**30,attempts=attempts,
        model_activations_admitted=False,full_model_memory_admitted=False,MFU_qualified=False)
    return report,plan,compiled


def test_six_rank_mapping_and_two_pass_natural_tail_coverage():
    total=0
    for rank in range(6):
        report,plan,compiled=packet_fixture(rank);total+=reader.wire(report,plan,compiled,rank)['packet_checks']
    assert total==3840


@pytest.mark.parametrize('change',['duplicate','tail'])
def test_zero_difference_counts_still_require_exact_wire_packets(change):
    report,plan,compiled=packet_fixture(0)
    if change=='duplicate':report['checks'][0]=deepcopy(report['checks'][1])
    else:report['checks'][-1]['end']+=1
    with pytest.raises(AssertionError):reader.wire(report,plan,compiled,0)


def test_exact_payloads_do_not_admit_open_progress_workers():
    report,plan,compiled=packet_fixture(0);report['attempts'][-1]['host_relay']['progress_workers_closed']=False
    with pytest.raises(AssertionError):reader.wire(report,plan,compiled,0)


def test_source_drift_rejects_even_completed_zero_exit_job(tmp_path):
    source=tmp_path/'source.py';source.write_text('original');digest=reader.sha(source);source.write_text('changed')
    (tmp_path/'job.json').write_text(json.dumps(dict(label='proof',gpus=list(range(6)),source_sha256={str(source):digest})))
    (tmp_path/'receipt.json').write_text(json.dumps(dict(label='proof',gpus=list(range(6)),reason='completed',exit_code=0,timed_out=False)))
    with pytest.raises(AssertionError,match='source.py'):reader.closed(tmp_path)


def decoder_only_job(tmp_path):
    """Synthetic CPU records exercise composition, not GPU qualification."""
    def write(path,value):path.write_text(json.dumps(value));return dict(path=str(path),sha256=reader.sha(path))
    operation=tmp_path/'operation.json';operation_ref=write(operation,dict(CPU_fixture=True))
    root=tmp_path/'worker';root.mkdir();children=[];results=[];retained={}
    for card in (2,5):
        directory=root/f'gpu{card}';directory.mkdir();report,plan=decoder(card)
        plan['local_range_forward_operation']=report['local_range_operation']=operation_ref
        report['reused_represented_inputs']=[];report['rebuilt_retired_inputs']=card==2;expected={}
        for field,filename,key in [('inputs','represented_inputs.safetensors','document0'),('document1_inputs','represented_document1_inputs.safetensors','document1')]:
            path=directory/filename
            if card==2:path.write_bytes(key.encode());retained[filename]=dict(path=str(path),sha256=reader.sha(path))
            else:
                path.symlink_to(retained[filename]['path']);report['reused_represented_inputs'].append(dict(path=str(path),retained=retained[filename],all_words_checked=True,symlink=True))
            report[field]=dict(path=str(path),sha256=reader.sha(path));expected[key]=reader.sha(path)
        plan['expected_represented_input_sha256']=expected
        if card==2:plan['rebuild_retired_inputs']=True
        else:plan['retained_represented_inputs']=retained
        for field,identity in [('native_references','document'),('candidate_LoRA_gradients','attempt')]:
            report[field]=[]
            for index in range(2):
                path=directory/f'{field}_{index}.safetensors';path.write_bytes(b'CPU fixture')
                report[field].append(dict(path=str(path),sha256=reader.sha(path),**{identity:index}))
        children.append(write(tmp_path/f'plan_gpu{card}.json',plan));write(directory/'result.json',report)
        results.append(dict(physical_gpu=card,exit_code=0,path=str(directory/'result.json')))
    plan_path=tmp_path/'controller.json';reference=write(plan_path,dict(mode='decoder_only',source_sha256={},stage_plans=children))
    write(root/'result.json',dict(complete=True,passed=True,source_sha256={},decoder_only=True,stages=results,wire=None,
        model_admitted=False,MFU_qualified=False,training_quality_qualified=False))
    write(tmp_path/'job.json',dict(label='proof',gpus=list(range(6)),source_sha256={reference['path']:reference['sha256']},command=['python','worker.py','--plan',str(plan_path)]))
    write(tmp_path/'receipt.json',dict(label='proof',gpus=list(range(6)),reason='completed',exit_code=0,timed_out=False))
    return tmp_path


def test_decoder_only_checks_rebuilt_and_linked_inputs_without_wire_claim(tmp_path):
    result=reader.closed(decoder_only_job(tmp_path))
    assert result['passed'] and result['decoder_only'] and result['wire']==[] and not result['actual_wire_qualified']
    assert len(result['stages'])==2 and not result['model_admitted'] and not result['MFU_qualified']


def test_decoder_only_requires_explicit_matching_plan(tmp_path):
    directory=decoder_only_job(tmp_path);path=directory/'controller.json';plan=json.loads(path.read_text());del plan['mode'];path.write_text(json.dumps(plan))
    job_path=directory/'job.json';job=json.loads(job_path.read_text());job['source_sha256'][str(path)]=reader.sha(path);job_path.write_text(json.dumps(job))
    with pytest.raises(AssertionError):reader.closed(directory)
