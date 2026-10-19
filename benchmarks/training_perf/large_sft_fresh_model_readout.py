"""Fresh model execution/work audit; no sustained or quality qualification."""
import argparse
import json
import math
from pathlib import Path

try:
    from . import large_sft_fresh_model as model
except ImportError:
    import large_sft_fresh_model as model

base=model.base
legacy=model.parent.parent


def check_trajectory(plan,result,row,repetition):
    reference=plan['first_gradient_reference'] if repetition<2 else None
    norm=row['adapter_grad_norm'];assert math.isfinite(norm) and norm>0
    assert row['reference_grad_norm']==reference
    record=result['gradient_trajectory_diagnostics'][repetition]
    assert record['repetition']==repetition and record['actual_norm']==norm and record['reference_norm']==reference
    assert record['diagnostic_only']
    if reference is not None:
        error=abs(norm-reference)/reference
        assert record['relative_error']==error and record['original_gate_passed']==(error<=.05)


def audit_source():
    original=legacy.audit_source()
    before="reference=plan['reference_gradient_norms'][repetition]"
    after="reference=plan['first_gradient_reference'] if repetition<2 else None"
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


def validate_results(plan,results):
    model.validate_plan(plan);compiled,cases=legacy.parent.programs(plan)
    def host(cache,width,rank):
        count=cases[compiled['gpus'].index(rank)]['host_slots']
        assert cache['shared_host_slots'] and cache['physical_host_slots']==count and cache['retained_host_leases']==0
        assert cache['host_capacity_bytes']==count*1024*width*2
    scope={**legacy.parent.storage._audit,'schedule':legacy.schedule,
        '_host_fields':legacy.roots.host_fields,'_check_host':host,'check_trajectory':check_trajectory}
    exec(compile(audit_source(),__file__+':original_deep_layer_work_and_storage_checks','exec'),scope)
    report=scope['validate_results'](plan,results)
    for rank,result in enumerate(results):
        expected=plan['effective_allocator_caps_bytes'][str(rank)]
        assert result['effective_allocator_cap_bytes']==expected and result['peak_Torch_reserved_plus_external_bytes']<=expected
        assert result['external_KV_physical_bytes']==legacy.parent.external_KV(plan,rank)
        assert result['Torch_quota_rounding_margin_bytes']==legacy.MARGIN and result['CUDA_DEVICE_MAX_CONNECTIONS']=='8'
        assert result['all_wire_buffers_expandable'] and result['shared_position_tables']['all_prefix_bytes_exact']
        assert len(result['shared_position_tables']['native_generation_checks'])==72
        assert result['overlap_cleanup']==dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
        assert len(result['owned_document_gradients'])==len(result['stage_service_profiles'])==len(result['overlap_lifetimes'])==3
        for record in result['owned_document_gradients']:assert base.sha(record['path'])==record['sha256']
        scalar=result['checkpoint_layer_scalars']
        assert scalar['layers']==60 and scalar['all_checkpoint_scalar_bytes'] and scalar['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
        assert result['local_range_binding']['restored'] and not result['local_range_binding']['failed'] and not result['selective_fast_VJP']
        _,first,last=next(row for row in legacy.STAGES if row[0]==rank)
        closed=result['prepared_weights_after_close'];assert closed['current_raw_bytes']==0 and closed['tables_retired']
        assert closed['cold_group_retirements']==4*(last-first)
        roots=result['root_anchor_binding'];assert roots['restored'] and not roots['debug_hashes'] and roots['H2D_allocation_stream']=='copy'
        assert len(roots['contexts'])==cases[compiled['gpus'].index(rank)]['contexts']
        for context in roots['contexts']:
            assert context['all_owners_closed'] and context['stride']==3 and context['anchors']==list(range(first,last,3))
            assert context['root_byte_hash_checks']==context['stored_forward_root_hashes']==context['debug_root_D2H_bytes']==0
        assert result['quality_qualification_user_decision']==plan['quality_qualification_user_decision']
        assert len(result['optimizer_update_evidence'])==len(result['gradient_trajectory_diagnostics'])==3
        for rep,record in enumerate(result['optimizer_update_evidence']):
            assert record['repetition']==rep and record['parameters']==220
            assert record['finite_adapters_and_Adam_moments'] and record['actual_adapter_bytes_changed']
            assert record['before_sha256']!=record['after_sha256']
        stats=result['selective_BF16_FP32_VJP']
        assert stats['fast_calls']==0 and stats['native_calls']>0 and stats['restored']
        for lifetime in result['overlap_lifetimes']:
            relay=lifetime['transport']['host_relay'];stage=compiled['gpus'].index(rank)
            assert relay==dict(policy=model.parent.wire.POLICY,progress_workers_closed=True,
                pinned_host_bytes=(compiled['input_slots'][stage]+compiled['output_slots'][stage])*compiled['packet_capacity_bytes'],
                only_CPU_byte_tensors_submitted_to_Gloo=True,original_default_NCCL_world_preserved=True)
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    index=layer['index'];cache=layer['value_cache']
                    assert cache['stored_host_fields']==[name for name,_ in legacy.roots.host_fields(first,index,index in legacy.GPU_MLP)]
                    assert cache['root_anchor_stride']==3 and cache['host_root_anchor']==((index-first)%3==0)
                    if index%6==5:
                        assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS' and layer['finished_FP32_pending_is_None']
                        assert layer['pending_release_uses_requested_bytes']
                        assert layer['finished_FP32_pending_bytes_released']==compiled['lengths'][document['document']]*4*512*4*2
                    else:
                        qkv=layer['native_QKV_lookahead']
                        assert qkv['base_captures']==qkv['base_hits']==93 and qkv['base_debug_native_checks']==0
                        assert qkv['prepares']==qkv['discarded_O_stubs']==31 and qkv['extra_root_events_joined']
                        assert qkv['actual_root_H2D_accounted_by_anchor_cache']
    for rep in range(3):
        for field in ('before_sha256','after_sha256'):
            assert len({r['optimizer_update_evidence'][rep][field] for r in results})==1
        assert all(math.isfinite(v) and v>=0 for v in results[5]['rows'][rep]['global_loss_contributions'])
    return {**report,'all_three_actual_updates_finite_and_identical_across_ranks':True,
        'full_model_memory_admitted_for_this_short_run':True,'selective_fast_VJP':False,
        'prepared_weight_standalone_cost_gate_passed':False,
        'prepared_weight_cost_failure_retained':plan['marlin_native_decode_operation'],
        'gradient_trajectory_diagnostics':results[0]['gradient_trajectory_diagnostics']}


def closed(directory):
    directory=Path(directory);job=base.read(directory/'job.json');launch=base.read(directory/'launch.json');receipt=base.read(directory/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    assert launch['gpus']==job['gpus']==list(range(6)) and launch['job_sha256']==base.sha(directory/'job.json')
    assert launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():assert base.sha(directory/'sources'/digest)==digest,name
    plan_path=job['command'][job['command'].index('--plan')+1];assert base.sha(plan_path)==job['source_sha256'][plan_path]
    plan=base.read(plan_path);worker=directory/'worker';summary=base.read(worker/'summary.json')
    assert summary['passed'] and summary['peak_trainer_rss_bytes']<=164*2**30
    assert not summary['energy_capture_error'] and all(code==0 for code in summary['exit_codes'])
    report=validate_results(plan,[base.read(worker/f'rank{r}.result.json') for r in range(6)])
    states=[base.read(worker/f'rank{r}.training-state.json') for r in range(6)]
    assert [s['rank'] for s in states]==list(range(6))
    assert len({(p.stat().st_dev,p.stat().st_ino) for p in worker.glob('rank*.training-state.safetensors')})==1
    for state in states:
        proof=state['shared_export'];assert proof['all_adapter_and_tensor_Adam_bytes_equal'] and proof['physical_state_files']==1
        assert len(proof['replica_tensor_sha256'])==6 and len(set(proof['replica_tensor_sha256']))==1
    return dict(schema='large_sft_fresh_model_profile_v1',passed=True,**report,
        peak_trainer_rss_GiB=summary['peak_trainer_rss_bytes']/2**30,whole_queue_job_seconds=receipt['wall_seconds'],
        global_arithmetic_fresh_FP64_qualified=False,MFU_qualified=False,sustained600s_qualified=False,
        training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
