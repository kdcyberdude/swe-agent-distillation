"""Bounded full-model pilot of the fixed six-document receive-ahead schedule.

Preserve the qualified operation math and original SFT objective/update loop.
Memory fit, performance and common-native held-out quality need fresh evidence.
"""
import argparse
import json
import os
import signal
from pathlib import Path
import sys
import traceback
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_single_bf16_high_pipeline as parent
    from . import large_sft_overlap_training as training
    from . import large_sft_overlap_wire_schedule as compiler
    from . import large_sft_lossless_MLP_pipeline as storage
except ImportError:
    import large_sft_single_bf16_high_pipeline as parent
    import large_sft_overlap_training as training
    import large_sft_overlap_wire_schedule as compiler
    import large_sft_lossless_MLP_pipeline as storage

base=parent.base
GPU_MLP=(6,7,8,14,15,16,18,19,25,26,27,28,36,37,38,39,40,42,43,44,45,46,54,55,56,57,58)


def programs(plan):
    reference=plan['overlap_wire_programs'];assert base.sha(reference['path'])==reference['sha256']
    compiled=base.read(reference['path'])['records'][1]['compiled']
    reference=plan['six_document_planning'];assert base.sha(reference['path'])==reference['sha256']
    record=base.read(reference['path'])['records'][1]
    assert record['repetition']==1 and record['variant']=='last_stage_natural_cap'
    cases=[dict(page_mapping=[row['page_mapping'][str(doc)] for doc in range(6)],host_slots=row['peak_live_host_blocks'],
        contexts=row['max_document_contexts']) for row in record['stages']]
    assert compiled['gpus']==[row['physical_gpu'] for row in record['stages']]==[2,0,3,1,4,5]
    assert compiled['lengths']==list(training.mixed.memory.TOTALS) and compiler.drain(compiled)['complete']
    return compiled,cases


def external_KV(plan,rank):
    compiled,cases=programs(plan);stage=compiled['gpus'].index(rank)
    _,first,last=next(row for row in plan['token_stages'] if row[0]==rank)
    return sum(index%6==5 for index in range(first,last))*training.mixed.memory.slots(cases[stage]['page_mapping'])*8*training.mixed.memory.PAGE


def make_execution(scope):
    compiled,cases=programs(scope['plan']);stage=scope['stage_index']
    execution=training.Overlap(scope['torch'],scope['dist'],scope['policy'],scope['native'],scope['indices'],stage,
        compiled,cases[stage],scope['positions'],[index for index in GPU_MLP if index in scope['indices']])
    scope['report']['shared_position_tables']=execution.position_proof
    assert all(parent.parent.parent.parent.canary.expandable_storage(scope['torch'],value)
        for value in execution.runtime.input_buffers+execution.runtime.output_buffers)
    scope['report']['all_wire_buffers_expandable']=True
    return execution


def record_profile(scope):
    scope['report'].setdefault('stage_service_profiles',[]).append(scope['execution'].collect(scope['repetition']))
    # Route reads this independent send buffer; it does not mutate it. Preserve
    # the actual per-document owned sums so later diagnostics can precede AVG.
    # Export after the original step clock; complete-loop timing includes it.
    from safetensors.torch import save_file
    path=scope['output']/f"rank{scope['rank']}.rep{scope['repetition']}.owned_document_gradients.safetensors"
    entries=[row for row in scope['description']['entries'] if row['owner']==scope['rank']]
    save_file(dict(owned_document_gradients=scope['send'].detach().cpu().contiguous()),str(path),
        metadata=dict(entries=json.dumps(entries,sort_keys=True),scope='BF16 owned per-document sums before original native AVG'))
    scope['report'].setdefault('owned_document_gradients',[]).append(dict(repetition=scope['repetition'],path=str(path),sha256=base.sha(path)))


def retain_failure(scope):
    scope['report']['failure_traceback']=traceback.format_exc()
    parent._worker.__globals__['_retain_failure_snapshot'](scope)
    scope['publish']()
    sys.stderr.write(scope['report']['failure_traceback']);sys.stderr.flush()
    # A failed rank cannot complete pending peer requests. Exit after retaining
    # evidence instead of blocking in process-group destruction before raising.
    os._exit(1)


def source():
    original=parent.parent.parent.source()
    begin=original.index('                losses=[];documents=[];hidden=incoming=final_states=final_gradient=None\n')
    end=original.index('                received=routing.route(',begin)
    serialized=original[begin:end]
    seams=[
        ('    torch.cuda.set_per_process_memory_fraction(effective_cap/props.total_memory,rank)',
         '    external_KV=_external_KV(plan,rank)\n    torch.cuda.set_per_process_memory_fraction((effective_cap-external_KV)/props.total_memory,rank)',1),
        ('            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap)',
         '            peak_GPU_reserved_bytes=torch.cuda.max_memory_reserved(),allocator_cap_bytes=cap,\n'
         '            external_KV_physical_bytes=external_KV,peak_Torch_reserved_plus_external_bytes=torch.cuda.max_memory_reserved()+external_KV)',1),
        ('        execution=layers.Stage(torch,policy,indices,native,lengths[0],positions(lengths[0]),\n'
         '            GPU_MLP=[index for index in schedule.GPU_MLP if index in indices])',
         '        execution=_make_execution(locals())',1),
        ('            contexts.enter_context(execution.binding())\n',
         '            # Each update binds its active document contexts inside execute.\n',1),
        (serialized,'                documents,losses=execution.execute(locals())\n',1),
        ("        report['prepared_weights_after_close']=weight_cache.report()",
         "        report['overlap_cleanup']=execution.close()\n        report['prepared_weights_after_close']=weight_cache.report()",1),
        ('        assert report[\'peak_GPU_allocated_bytes\']<=effective_cap and report[\'peak_GPU_reserved_bytes\']<=effective_cap',
         "        assert report['peak_GPU_allocated_bytes']<=effective_cap and report['peak_GPU_reserved_bytes']+external_KV<=effective_cap",1),
    ]
    return training.mixed.local.replace(original,seams)


_scope={**parent._worker.__globals__,'_external_KV':external_KV,'_make_execution':make_execution,
    '_record_stage_profile':record_profile,'_retain_failure_snapshot':retain_failure,'__doc__':__doc__}
exec(compile(source(),__file__+':original_update_receive_ahead_decoder','exec'),_scope)
_worker=_scope['rank_main']


def rank_main(plan,output):
    with parent.parent.parent.setup_worker.cache.binding() as proof:_worker(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result['immutable_setup_cache']=proof;base.write(path,result)


def validate_plan(plan):
    reference=plan['serialized_control_plan'];assert base.sha(reference['path'])==reference['sha256']
    control=base.read(reference['path']);checked=parent.validate_plan(control)
    # Validate the actual retained control instead of disguising a changed plan
    # as its31-cache serialized worker. Everything outside these dispatch/storage
    # and provenance fields must still have the control's exact value.
    changed={'schema','status','job_label','plan_path','artifact_directory','source_sha256','cost','decision','scope',
        'entry_script','readout_script','queue_directory','token_GPU_MLP','stage_service_profile','serialized_control_plan',
        'six_document_planning','overlap_wire_programs','mixed_decoder_admission','expandable_wire_admission',
        'six_document_KV_admission','receive_ahead_overlap'}
    assert set(plan)-set(control)<=changed
    assert all(key in plan and plan[key]==value for key,value in control.items() if key not in changed)
    assert plan['receive_ahead_overlap'] is True and plan['token_GPU_MLP']==list(GPU_MLP)
    assert Path(plan['queue_directory']).name==plan['job_label'] and Path(plan['queue_directory']).parent.name=='jobs'
    assert plan['mode']=='pilot' and plan['updates']==2 and plan['minimum_seconds']==0
    assert plan['cost']==control['cost'] and plan['stage_service_profile'] is True
    for key in ('mixed_decoder_admission','expandable_wire_admission','six_document_KV_admission'):
        reference=plan[key];assert base.sha(reference['path'])==reference['sha256']
        admission=base.read(reference['path']);assert admission['admitted']
        for name,digest in admission['source_sha256'].items():assert plan['source_sha256'][name]==digest
        if key=='mixed_decoder_admission':
            assert admission['both_architectures_768_packet_and_120_LoRA_checks_passed'] and admission['original_FP64_semantic_outlier_policy_unchanged']
        if key=='expandable_wire_admission':assert admission['model_allocator_wire_progress_and_storage_admitted'] and admission['all_actual_wire_buffers_expandable']
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    programs(plan)
    return {**plan,'_checkpoint_identity_verified':checked['_checkpoint_identity_verified']}


def cleanup_ranks(output,plan_path):
    records=[]
    for path in sorted(output.glob('rank*.boot.json')):
        boot=base.read(path);pid=boot['pid']
        try:command=Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        except FileNotFoundError:continue
        if not command or '--rank' not in command or str(Path(__file__).absolute()) not in command:continue
        if '--plan' not in command or command[command.index('--plan')+1]!=str(plan_path):continue
        try:os.kill(pid,signal.SIGKILL)
        except ProcessLookupError:continue
        records.append(dict(rank=boot['rank'],pid=pid,signal='SIGKILL',command=command))
    if records:base.write(output/'controller_rank_cleanup.json',dict(ranks=records,scope='Only exact boot PID, entry script and plan path matches'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    if args.rank:return rank_main(validate_plan(base.read(args.plan)),args.output)
    plan_path=args.plan.absolute()
    controller=FunctionType(base.controller.__code__,{**vars(base),'validate_plan':validate_plan,'ENTRY':Path(__file__).absolute()},'controller')
    try:return controller(plan_path,args.output)
    finally:cleanup_ranks(args.output,plan_path)


def audit_source():
    return training.mixed.local.replace(storage.audit_source(),[
        ("                    assert cache['host_capacity_bytes']==32212*width*2",
         "                    _check_shared(cache,width,rank)",1),
    ])


def validate_results(plan,results):
    compiled,cases=programs(plan)
    def check_shared(cache,width,rank):
        count=cases[compiled['gpus'].index(rank)]['host_slots']
        assert cache['shared_host_slots'] and cache['physical_host_slots']==count
        assert cache['host_capacity_bytes']==count*1024*width*2 and cache['retained_host_leases']==0
    schedule=SimpleNamespace(**{**vars(storage._schedule),'GPU_MLP':GPU_MLP})
    scope={**storage._audit,'schedule':schedule,'_check_shared':check_shared}
    exec(compile(audit_source(),__file__+':shared_capacity_original_work_audit','exec'),scope)
    validate=FunctionType(storage.parent.validate_results.__code__,{**vars(storage.parent),
        'validate_plan':validate_plan,'_audit_scope':scope},'validate_results')
    report=validate(plan,results);local=global_scopes=cached=0
    for rank,result in enumerate(results):
        expected=(28 if rank in (0,1,5) else 22)*2**30
        assert result['effective_allocator_cap_bytes']==expected
        assert result['peak_Torch_reserved_plus_external_bytes']<=expected
        assert result['external_KV_physical_bytes']==external_KV(plan,rank)
        assert result['all_wire_buffers_expandable'] and result['shared_position_tables']['all_prefix_bytes_exact']
        assert len(result['shared_position_tables']['native_generation_checks'])==72
        assert result['overlap_cleanup']==dict(all_external_KV_resources_released=True,all_document_bindings_restored=True)
        assert len(result['owned_document_gradients'])==len(result['stage_service_profiles'])==len(result['overlap_lifetimes'])==3
        for value in result['owned_document_gradients']:assert base.sha(value['path'])==value['sha256']
        for row in result['rows']:
            for document in row['documents']:
                for layer in document['execution']['layers']:
                    cached+=layer['index'] in GPU_MLP
                    if layer['index']%6==5:
                        assert layer['actual_high_only_PDS_backend']=='sft_single_BF16_high_PDS' and layer['finished_FP32_pending_is_None']
                        assert layer['pending_release_uses_requested_bytes'] and layer['finished_FP32_pending_bytes_released']==training.mixed.memory.TOTALS[document['document']]*4*512*4*2
                        global_scopes+=1
                    else:
                        proof=layer['native_QKV_lookahead']
                        assert proof['base_captures']==proof['base_hits']==93 and proof['base_debug_native_checks']==0
                        assert proof['prepares']==proof['discarded_O_stubs']==31 and proof['extra_root_events_joined']
                        local+=1
    assert (cached,local,global_scopes)==(486,900,180)
    return {**report,'lossless_device_MLP_cache_scopes_checked':cached,'native_local_KV_lookahead_scopes_checked':local,
        'native_global_high_PDS_scopes_checked':global_scopes,'full_model_memory_admitted_for_this_short_run':True}


def readout(directory):
    audit=storage.parent.parent.losses
    function=FunctionType(audit.readout.__code__,{**vars(audit),'validate_results':validate_results},'readout')
    return {**function(directory),'schema':'large_sft_receive_ahead_overlap_pilot_readout_v1','scope':__doc__,
        'numerical_qualified':False,'training_quality_qualified':False,'MFU_qualified':False}


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
