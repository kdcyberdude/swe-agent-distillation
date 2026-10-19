"""Read a closed decoder/wire proof without admitting model MFU or quality."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):return json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def stage(report,plan):
    assert report['schema']=='large_sft_local_range_decoder_rolling_v1'
    assert report['complete'] and report['passed'] and report['physical_gpu']==plan['physical_gpu']
    assert report['source_sha256']==plan['source_sha256']
    assert report['owned_methods_restored'] and report['streams_joined'] and report['two_document_stage_bindings_restored']
    assert report['arithmetic_correspondence_only'] and not report['attention_backward_changed']
    assert report['reference_attention']=='unchanged_centered_full_document_forward_and_original_native_VJP'
    bound=report['local_range_binding'];controls=report['full_centered_reference_binding']
    assert bound['created']>0 and bound['restored'] and not bound['failed']
    assert controls['created']>0 and controls['restored_cores']==controls['created'] and controls['restored']
    assert report['local_range_operation']==plan['local_range_forward_operation']
    cap=(22 if plan['physical_gpu']==2 else 28)*2**30
    assert plan['physical_gpu'] in (2,5) and report['allocator_cap_bytes']==cap
    assert 0<report['peak_GPU_allocated_bytes']<=report['peak_GPU_reserved_bytes']<=cap
    scalar=report['checkpoint_layer_scalars']
    assert scalar['layers']==len(scalar['values'])==60 and scalar['all_checkpoint_scalar_bytes']
    assert scalar['sha256']==plan['expected_checkpoint_layer_scalar_sha256']
    assert report['document_fixture_indices']==[2,1] and report['document_tokens']==[32212,32101]
    assert report['logical_document_fixture_indices']==[2,1,2]
    assert report['three_logical_visits_with_live_other_document_reset'] and report['shared_pool_count']==3
    expected={(attempt,doc,phase,start,min(start+1024,total)) for attempt in range(2)
        for doc,total in enumerate((32212,32101,32212)) for phase in ('forward','backward') for start in range(0,total,1024)}
    checks=report['checks'];identities=[tuple(row[k] for k in ('attempt','document','phase','start','end')) for row in checks]
    assert len(identities)==len(set(identities))==384 and set(identities)==expected
    assert all(row['finite'] and row['all_output_bytes' if row['phase']=='forward' else 'all_input_gradient_bytes'] for row in checks)
    assert len(report['attempts'])==2
    names=None
    for attempt,row in enumerate(report['attempts']):
        assert row['attempt']==attempt and row['all_separate_document_gradients_exact']
        gradients=row['LoRA_parameter_checks'];keys=[(g['document'],g['name']) for g in gradients]
        selected={g['name'] for g in gradients};names=selected if names is None else names
        assert len(selected)==12 and selected==names and len(keys)==len(set(keys))==36
        assert set(keys)=={(doc,name) for doc in range(3) for name in names}
        assert all(g['all_gradient_bytes'] and g['finite'] for g in gradients)
        pools=row['shared_pool_ownership'];assert set(pools)=={'0','1','2'}
        assert all(p['peak_live_slots']==40 and p['acquires']==p['retirements']==96*(attempt+1) and p['all_slots_released'] for p in pools.values())
        assert [d['document'] for d in row['documents']]==[0,1,2]
        for document in row['documents']:
            execution=document['execution'];assert execution['host_mutation_guard']=='document/generation/committed-slot-version'
            layers=execution['layers'];assert [layer['index'] for layer in layers]==[0,1,2]
            for layer in layers:
                look=layer['native_QKV_lookahead'];cache=layer['value_cache']
                assert look['base_debug_native_checks']==(93 if attempt==0 else 0)
                assert look['prepares']==31 and look['base_captures']==look['base_hits']==93
                assert look['extra_root_events_joined'] and look['fresh_base_outputs']==3
                assert cache['closed'] and cache['lossless_GPU_MLP']==(layer['index']==1)
                assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
    assert not report['model_admitted'] and not report['MFU_qualified'] and not report['training_quality_qualified']
    return dict(physical_gpu=plan['physical_gpu'],packet_checks=384,LoRA_checks=72,allocator_cap_bytes=cap)


def wire(report,plan,compiled,rank):
    assert report['rank']==report['device_index']==rank and report['stage']==compiled['gpus'].index(rank)
    assert report['passed'] and report['all_packet_bits_exact'] and report['all_requests_completed']
    assert report['source_sha256']==plan['source_sha256'] and report['TORCH_NCCL_BLOCKING_WAIT']=='0'
    program=compiled['programs'][report['stage']]
    expected=[(cycle,row['input_message'],row['document'],row['start'],row['end']) for cycle in range(2)
        for row in program if row['kind']=='compute' and row['input_slot'] is not None]
    assert [tuple(row[k] for k in ('cycle','message','document','start','end')) for row in report['checks']]==expected
    assert all(row['different_coordinates']==0 for row in report['checks'])
    buffers=report['expandable_wire_buffers']
    assert buffers['all_actual_buffers_expandable'] and buffers['configuration']==plan['allocator_configuration']
    stage_index=report['stage'];slots=compiled['input_slots'][stage_index]+compiled['output_slots'][stage_index]
    assert buffers['input_buffers']==compiled['input_slots'][stage_index] and buffers['output_buffers']==compiled['output_slots'][stage_index]
    assert 0<report['peak_GPU_allocated_bytes']<=report['peak_GPU_reserved_bytes']<=plan['GPU_cap_bytes']
    assert 0<report['peak_host_RSS_bytes']<=plan['rank_host_cap_bytes'] and len(report['attempts'])==2
    for cycle,row in enumerate(report['attempts'],1):
        assert row['passes']==cycle and row['computes']==384*cycle
        assert row['receives']==len(expected)//2*cycle and row['sends']==sum(r['kind']=='send' for r in program)*cycle
        assert row['all_logical_owners_closed'] and row['all_requests_joined_to_current_stream']
        relay=row['host_relay'];assert relay['policy']==plan['host_relay_policy']
        assert relay['progress_workers_closed'] and relay['only_CPU_byte_tensors_submitted_to_Gloo'] and relay['original_default_NCCL_world_preserved']
        assert relay['pinned_host_bytes']==slots*compiled['packet_capacity_bytes']
    assert report['attempts'][-1]['pending_send_reuses']>0
    assert not report['model_activations_admitted'] and not report['full_model_memory_admitted'] and not report['MFU_qualified']
    return dict(rank=rank,packet_checks=len(expected),all_workers_and_requests_closed=True)


def closed(directory):
    try:from . import large_sft_overlap_wire_schedule as schedule
    except ImportError:import large_sft_overlap_wire_schedule as schedule
    directory=Path(directory);job=read(directory/'job.json');receipt=read(directory/'receipt.json')
    assert receipt['label']==job['label'] and receipt['reason']=='completed' and receipt['exit_code']==0 and not receipt['timed_out']
    assert receipt['gpus']==job['gpus']==list(range(6))
    checked={}
    def verify(record):
        path=Path(record['path']);key=str(path.resolve())
        if key not in checked:checked[key]=sha(path)
        assert checked[key]==record['sha256'],str(path)
        return path
    def sources(plan):
        for path,digest in plan['source_sha256'].items():verify(dict(path=path,sha256=digest))
    def reused(rows,expected):
        assert len(rows)==len(expected) and {Path(row['path']).name for row in rows}==set(expected)
        for row in rows:
            path=Path(row['path']);record=expected[path.name]
            assert row['retained']==record and row['all_words_checked'] and row['symlink'] and path.is_symlink()
            assert path.resolve()==verify(record).resolve()
    sources(job);argv=job['command'];plan_path=Path(argv[argv.index('--plan')+1])
    assert str(plan_path) in job['source_sha256'];plan=read(plan_path);sources(plan)
    root=directory/'worker';report=read(root/'result.json')
    assert report['complete'] and report['passed'] and report['source_sha256']==plan['source_sha256']
    decoder_only=plan.get('mode')=='decoder_only'
    assert report.get('decoder_only',False)==decoder_only
    assert not report['model_admitted'] and not report['MFU_qualified'] and not report['training_quality_qualified']
    assert len(plan['stage_plans'])==len(report['stages'])==2
    stages=[]
    for card,reference,row in zip((2,5),plan['stage_plans'],report['stages']):
        child=read(verify(reference));sources(child)
        assert child['physical_gpu']==row['physical_gpu']==card and row['exit_code']==0
        path=root/f'gpu{card}'/'result.json';assert Path(row['path'])==path
        result=read(path);stages.append(stage(result,child));verify(child['local_range_forward_operation'])
        if child.get('rebuild_retired_inputs'):
            assert card==2 and result['rebuilt_retired_inputs'] and not result['reused_represented_inputs']
            assert not child.get('retained_represented_inputs')
            assert all(not Path(result[key]['path']).is_symlink() for key in ('inputs','document1_inputs'))
        else:reused(result['reused_represented_inputs'],child['retained_represented_inputs'])
        for key,name in (('inputs','document0'),('document1_inputs','document1')):
            assert result[key]['sha256']==child['expected_represented_input_sha256'][name];verify(result[key])
        assert len(result['native_references'])==len(result['candidate_LoRA_gradients'])==2
        assert [r['document'] for r in result['native_references']]==[0,1]
        assert [r['attempt'] for r in result['candidate_LoRA_gradients']]==[0,1]
        for reference in result['native_references']+result['candidate_LoRA_gradients']:verify(reference)
    wires=[]
    if decoder_only:assert report['wire'] is None and 'wire_plan' not in plan
    else:
        child=read(verify(plan['wire_plan']));sources(child);programs=read(verify(child['wire_programs']))
        compiled=programs['records'][child['wire_record']]['compiled'];assert schedule.drain(compiled)['complete']
        assert report['wire']['exit_code']==0 and Path(report['wire']['path'])==root/'wire'
        for rank in range(6):
            result=read(root/'wire'/f'rank{rank}'/'result.json');wires.append(wire(result,child,compiled,rank))
            reused(result['reused_base_pattern'],{'base_pattern.safetensors':child['retained_base_pattern']});verify(result['base_pattern'])
        assert sum(row['packet_checks'] for row in wires)==3840
    return dict(schema='large_sft_local_range_qualification_readout_v1',complete=True,passed=True,stages=stages,wire=wires,
        decoder_only=decoder_only,actual_wire_qualified=not decoder_only,
        all_source_and_retained_file_hashes_verified=True,model_admitted=False,MFU_qualified=False,training_quality_qualified=False,
        scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=closed(args.closed)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
