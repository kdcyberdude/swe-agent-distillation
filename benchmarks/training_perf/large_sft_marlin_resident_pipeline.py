"""Two-update full-model fit/cost screen for prepared-only weights and native31 caches.

Keep six natural documents, native owner forward, screened BF16 VJPs, original
document sums/NCCL AVG/clip/Adam and warm reset. No sustained or quality credit.
"""
import argparse
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_overlap_pipeline as parent
    from . import large_sft_dynamic_capacity_pipeline as control
    from . import large_sft_marlin_resident_cache_v3 as resident
    from . import large_sft_root_anchor_copy_stream_cache as anchors
    from . import large_sft_root_anchor_cache as roots
    from . import large_sft_high_BF16_VJP_pipeline as vjp
    from . import large_sft_token_pipeline_diagnostics as diagnostics
except ImportError:
    import large_sft_overlap_pipeline as parent
    import large_sft_dynamic_capacity_pipeline as control
    import large_sft_marlin_resident_cache_v3 as resident
    import large_sft_root_anchor_copy_stream_cache as anchors
    import large_sft_root_anchor_cache as roots
    import large_sft_high_BF16_VJP_pipeline as vjp
    import large_sft_token_pipeline_diagnostics as diagnostics

base=parent.base
STAGES=((2,0,9),(0,9,21),(3,21,29),(1,29,41),(4,41,48),(5,48,60))
GPU_MLP=(4,6,7,8,13,14,15,16,18,19,24,25,26,27,28,34,36,37,38,39,40,42,43,44,45,46,54,55,56,57,58)
MARGIN=32*2**20
schedule=SimpleNamespace(**{**vars(parent._scope['schedule']),'STAGES':STAGES,'GPU_MLP':GPU_MLP})
make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'GPU_MLP':GPU_MLP},'make_execution')


def reference(record):
    assert base.sha(record['path'])==record['sha256']
    return base.read(record['path'])


def validate_plan(plan):
    previous=reference(plan['prepared_only_control_plan']);control.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'cost','decision','scope','entry_script','readout_script','token_stages','token_GPU_MLP','checkpoint_identity',
        'prepared_only_control_plan','marlin_native_decode_operation','prepared_only_stage_proofs',
        'root_anchor_stride','root_hash_debug','root_anchor_allocation_stream','Torch_quota_rounding_margin_bytes',
        'canonical_replicated_endpoint_export'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==value for k,value in previous.items() if k not in changed),'Unapproved recipe change'
    assert plan['token_stages']==[list(row) for row in STAGES] and plan['token_GPU_MLP']==list(GPU_MLP)
    assert plan['mode']=='pilot' and plan['updates']==2 and plan['minimum_seconds']==0
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is False
    assert plan['root_anchor_allocation_stream']=='copy' and plan['Torch_quota_rounding_margin_bytes']==MARGIN
    assert plan['canonical_replicated_endpoint_export'] is True
    expected={**previous['cost'],'host_max_ram_gib':164}
    assert plan['cost']==expected,'Host limit must be distinctly below the interrupted181GiB class'
    assert Path(plan['queue_directory']).name==plan['job_label'] and Path(plan['queue_directory']).parent.name=='jobs'
    identity=plan['checkpoint_identity'];old=previous['checkpoint_identity']
    assert all(identity[key]==old[key] for key in ('path','bytes','header_sha256')) and identity['stat'][1:]==old['stat'][1:]
    checked=diagnostics.verify_checkpoint(identity)
    resident.validate_operation(plan['marlin_native_decode_operation'])
    assert set(plan['prepared_only_stage_proofs'])=={'0','3'}
    for rank in (0,3):
        proof=reference(plan['prepared_only_stage_proofs'][str(rank)])
        _,first,last=next(row for row in STAGES if row[0]==rank)
        assert proof['physical_gpu']==rank and proof['selected_layers']==list(range(first,last))
        assert proof['GPU_MLP']==[i for i in GPU_MLP if first<=i<last]
        assert proof['native_decode_operation']==plan['marlin_native_decode_operation']
        assert proof['all_original_source_backward_and_forward_hooks_restored']
        assert proof['per_document_BF16_gradient_tensors_exact']==12*sum(2 if i%6==5 else 4 for i in range(first,last))
        assert proof['actual_forward_root_hashes_exact']==0 and proof['headroom_bytes']>0
        assert proof['peak_Torch_reserved_plus_external_bytes']<=proof['original_combined_GPU_cap_bytes']
        debug=reference(proof['own_debug_proof'])
        assert debug['actual_forward_root_hashes_exact']==384*(last-first)
        assert debug['admitted_for_prepared_only_unhashed_stage']
        owner=proof['prepared_only_weight_owner'];assert owner['closed'] and not owner['failed']
        assert owner['current_raw_bytes']==0 and owner['tables_retired']
    paths=[p for p in plan['source_sha256'] if Path(p).name==vjp.ADMISSION];assert len(paths)==1
    admission=reference(dict(path=paths[0],sha256=plan['source_sha256'][paths[0]]))
    assert admission['admitted_for_bounded_current_model_screen'] and admission['all13_original_actual_cases_and5_shape_cases_passed']
    assert admission['original_fixed_FP64_and_zero_outlier_policy_unchanged'] and admission['historical_trajectory_failure_retained']
    for name,digest in admission['runtime_source_sha256'].items():assert plan['source_sha256'][name]==digest
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    parent.programs(plan)
    return {**plan,'_checkpoint_identity_verified':checked}


def record_profile(scope):
    parent.record_profile(scope)
    scope['report'].setdefault('selective_VJP_dispatch_by_update',[]).append(dict(repetition=scope['repetition'],**scope['vjp_stats']))


SEAMS=[
    ('    import torch\n',"    os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'\n    import torch\n"),
    ('    from training_state import export_training_state',
     '    from large_sft_replicated_state_export import export_training_state'),
    ('(effective_cap-external_KV)/props.total_memory','(effective_cap-external_KV-_quota_margin)/props.total_memory'),
    ("    report['allocator_headroom_bytes']=cap-effective_cap",
     "    report['allocator_headroom_bytes']=cap-effective_cap\n    report['Torch_quota_rounding_margin_bytes']=_quota_margin\n"
     "    report['CUDA_DEVICE_MAX_CONNECTIONS']=os.environ['CUDA_DEVICE_MAX_CONNECTIONS']"),
    ('            weight_cache=contexts.enter_context(prepared.binding(owner,indices,4*2**30,enabled=True))',
     "            weight_cache=contexts.enter_context(_resident.binding(policy,owner,indices,4*2**30,rank=rank,operation=plan['marlin_native_decode_operation']))\n"
     "            vjp_stats=weight_cache.stats\n            report['selective_BF16_FP32_VJP']=vjp_stats"),
]


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


_scope={**parent._scope,'schedule':schedule,'_make_execution':make_execution,'_resident':resident,
    '_record_stage_profile':record_profile,'_quota_margin':MARGIN,'__doc__':__doc__}
exec(compile(source(),__file__+':same_full_update_prepared_only_native31_roots','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    with anchors.binding(debug=False) as root_proof:
        with parent.parent.parent.parent.setup_worker.cache.binding() as setup_proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result.update(immutable_setup_cache=setup_proof,root_anchor_binding=root_proof)
    base.write(path,result)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


def audit_source():
    original=parent.storage.audit_source()
    changes=[
        ('                    width=10752 if GPU_MLP else 59136',
         "                    width=sum(w for _,w in _host_fields(first,layer['index'],GPU_MLP))"),
        ("                    assert cache['host_capacity_bytes']==32212*width*2",
         '                    _check_host(cache,width,rank)'),
    ]
    for before,after in changes:
        assert original.count(before)==1,before
        original=original.replace(before,after,1)
    return original


def validate_results(plan,results):
    validate_plan(plan)
    compiled,cases=parent.programs(plan)
    def host(cache,width,rank):
        count=cases[compiled['gpus'].index(rank)]['host_slots']
        assert cache['shared_host_slots'] and cache['physical_host_slots']==count and cache['retained_host_leases']==0
        assert cache['host_capacity_bytes']==count*1024*width*2
    scope={**parent.storage._audit,'schedule':schedule,'_host_fields':roots.host_fields,'_check_host':host}
    exec(compile(audit_source(),__file__+':native31_root_host_work_audit','exec'),scope)
    audit=FunctionType(parent.storage.parent.validate_results.__code__,{**vars(parent.storage.parent),
        'validate_plan':validate_plan,'_audit_scope':scope},'validate_results')
    report=audit(plan,results);cached=local=global_scopes=0
    for rank,result in enumerate(results):
        expected=(28 if rank in (0,1,5) else 22)*2**30
        assert result['CUDA_DEVICE_MAX_CONNECTIONS']=='8'
        assert result['effective_allocator_cap_bytes']==expected and result['Torch_quota_rounding_margin_bytes']==MARGIN
        assert result['peak_Torch_reserved_plus_external_bytes']<=expected
        assert result['external_KV_physical_bytes']==parent.external_KV(plan,rank)
        assert result['all_wire_buffers_expandable'] and result['shared_position_tables']['all_prefix_bytes_exact']
        assert len(result['shared_position_tables']['native_generation_checks'])==72
        assert result['overlap_cleanup']==dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
        assert len(result['owned_document_gradients'])==len(result['stage_service_profiles'])==len(result['overlap_lifetimes'])==3
        for value in result['owned_document_gradients']:assert base.sha(value['path'])==value['sha256']
        _,first,last=next(row for row in STAGES if row[0]==rank)
        closed=result['prepared_weights_after_close']
        assert closed['current_raw_bytes']==0 and closed['tables_retired'] and closed['cold_group_retirements']==4*(last-first)
        proof=result['root_anchor_binding']
        assert proof['restored'] and not proof['debug_hashes'] and proof['H2D_allocation_stream']=='copy'
        assert len(proof['contexts'])==cases[compiled['gpus'].index(rank)]['contexts']
        for context in proof['contexts']:
            assert context['all_owners_closed'] and context['stride']==3
            assert context['anchors']==list(range(first,last,3))
            assert context['root_byte_hash_checks']==context['stored_forward_root_hashes']==context['debug_root_D2H_bytes']==0
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    cache=layer['value_cache'];index=layer['index'];cached+=index in GPU_MLP
                    assert cache['stored_host_fields']==[n for n,_ in roots.host_fields(first,index,index in GPU_MLP)]
                    assert cache['root_anchor_stride']==3 and cache['host_root_anchor']==((index-first)%3==0)
                    if index%6==5:
                        assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS' and layer['finished_FP32_pending_is_None']
                        assert layer['pending_release_uses_requested_bytes'] and layer['finished_FP32_pending_bytes_released']==parent.training.mixed.memory.TOTALS[document['document']]*4*512*4*2
                        global_scopes+=1
                    else:
                        lookahead=layer['native_QKV_lookahead']
                        assert lookahead['base_captures']==lookahead['base_hits']==93 and lookahead['base_debug_native_checks']==0
                        assert lookahead['prepares']==lookahead['discarded_O_stubs']==31 and lookahead['extra_root_events_joined']
                        assert lookahead['actual_root_H2D_accounted_by_anchor_cache']
                        local+=1
    assert (cached,local,global_scopes)==(558,900,180)
    dispatch=vjp.check_dispatch(plan,results)
    return {**report,'selective_VJP_dispatch':dispatch,'native31_cache_scopes_checked':cached,
        'native_local_lookahead_scopes_checked':local,'native_global_high_PDS_scopes_checked':global_scopes,
        'full_model_memory_admitted_for_this_short_run':True}


def readout(directory):
    audit=parent.storage.parent.parent.losses
    function=FunctionType(audit.readout.__code__,{**vars(audit),'validate_results':validate_results},'readout')
    report=function(directory);job=base.read(directory/'job.json');plan=base.read(job['command'][job['command'].index('--plan')+1])
    summary=base.read(directory/'worker/summary.json')
    assert summary['peak_trainer_rss_bytes']<=plan['cost']['host_max_ram_gib']*2**30
    paths=[directory/f'worker/rank{rank}.training-state.safetensors' for rank in range(6)]
    assert len({(p.stat().st_dev,p.stat().st_ino) for p in paths})==1
    states=[base.read(directory/f'worker/rank{rank}.training-state.json') for rank in range(6)]
    assert [s['rank'] for s in states]==list(range(6))
    assert len({s['shared_export']['replica_tensor_sha256'][0] for s in states})==1
    for state in states:
        proof=state['shared_export'];assert proof['all_adapter_and_tensor_Adam_bytes_equal'] and proof['physical_state_files']==1
        assert proof['replica_tensor_sha256']==[proof['replica_tensor_sha256'][0]]*6
    return {**report,'schema':'large_sft_prepared_only_native31_root_pipeline_pilot_v1','scope':__doc__,
        'physical_endpoint_state_files':1,'MFU_qualified':False,'training_quality_qualified':False,'sustained600s_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
