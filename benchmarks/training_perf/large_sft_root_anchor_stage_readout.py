"""Audit closed root-anchor debug evidence; hashes exclude performance claims."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()


def matched_environment(job,launch,control):
    expected=control['environment']
    assert job['environment']==expected,'Allocator/launch configuration differs from control'
    assert all(launch['environment'].get(k)==v for k,v in expected.items()),'Launched environment differs from manifest'
    return dict(expected)


def readout(directory):
    read=lambda p:json.loads(Path(p).read_text())
    receipt=read(directory/'receipt.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'],'Closed successful job required'
    job=read(directory/'job.json');launch=read(directory/'launch.json')
    assert job['gpus']==list(range(6)) and job['max_ram_gib']==64 and job['timeout_seconds']==660
    assert launch['job_sha256']==sha(directory/'job.json') and launch['source_sha256']==job['source_sha256']
    for name,digest in job['source_sha256'].items():assert sha(name)==sha(directory/'sources'/digest)==digest,name
    plan=read(job['command'][job['command'].index('--plan')+1]);result=read(directory/'worker/result.json')
    assert result['complete'] and result['passed'] and result['schema']=='large_sft_root_anchor_stage_debug_v2'
    assert result['physical_gpu']==plan['physical_gpu']==3 and result['selected_layers']==list(range(20,29))
    assert result['GPU_MLP']==[25,26,27,28] and result['LoRA_B_operation_override']==.001
    assert result['debug_hashes_preclude_performance_claim'] and result['actual_SFT_FLOPs_credited']==0
    assert not result['model_integration_admitted']
    binding=result['root_anchor_binding'];assert binding['restored'] and binding['H2D_allocation_stream']=='compute' and binding['copy_waits_for_previous_compute_uses']
    contexts=binding['contexts'];assert len(contexts)==plan['mixed_case']['contexts']
    assert sum(r['root_byte_hash_checks'] for r in contexts)==sum(r['stored_forward_root_hashes'] for r in contexts)==3456
    assert sum(r['reconstructed_epilogues'] for r in contexts)==2304
    copied=Counter()
    for row in contexts:
        assert row['all_owners_closed'] and row['debug_hashes_preclude_performance_claim'] and row['stride']==3 and row['anchors']==[20,23,26]
        copied.update(row['actual_host_H2D_bytes_by_field'])
    total=sum((32140,32101,32212,32142,32078,32157))*2
    assert copied==dict(root=total*3*5376*2,O=total*9*5376*2,
        gate=total*5*21504*2,up=total*5*21504*2,down=total*5*5376*2),'Copied cache fields must be reused exactly once'
    assert len(result['attempts'])==2
    field_widths=dict(root=5376,O=5376,gate=21504,up=21504,down=5376)
    host_bytes=None;layer_scopes=0
    for attempt in result['attempts']:
        assert attempt['finite'] and [r['document'] for r in attempt['documents']]==list(range(6))
        for document in attempt['documents']:
            per_layer=0
            for layer in document['execution']['layers']:
                index=layer['index'];cache=layer['value_cache'];anchor=index in (20,23,26)
                assert cache['host_root_anchor']==anchor and cache['root_anchor_stride']==3
                fields=['root','O'] if index in result['GPU_MLP'] else list(field_widths)
                if not anchor:fields.remove('root')
                assert cache['stored_host_fields']==fields
                expected=plan['mixed_case']['host_slots']*1024*sum(field_widths[f] for f in fields)*2
                assert cache['host_capacity_bytes']==expected and cache['retained_host_leases']==0 and cache['closed']
                assert cache['puts']==cache['takes']==cache['prefetches']==32
                assert cache['GPU_MLP_encoded_remaining_bytes']==cache['GPU_MLP_encoded_remaining_blocks']==0
                if index%6!=5:
                    look=layer['native_QKV_lookahead'];assert look['prepares']==31 and look['extra_root_events_joined']
                    assert look['actual_root_H2D_accounted_by_anchor_cache'] and 'extra_root_H2D_bytes' not in look
                per_layer+=expected;layer_scopes+=1
            if host_bytes is None:host_bytes=per_layer
            assert host_bytes==per_layer
    assert layer_scopes==108 and host_bytes==result['unique_host_pool_bytes']
    reference=result['root_anchor_gradient_control'];assert sha(reference['path'])==reference['sha256']
    control=read(reference['path']);assert control['complete'] and control['passed']
    environment=matched_environment(job,launch,read(Path(reference['path']).parent.parent/'job.json'))
    assert result['inputs']['sha256']==control['inputs']['sha256'] and result['factory']==control['factory']
    assert result['checkpoint_layer_scalars']['sha256']==control['checkpoint_layer_scalars']['sha256']
    saved=6*plan['mixed_case']['host_slots']*1024*5376*2
    assert host_bytes+saved==control['unique_host_pool_bytes']
    import torch
    from safetensors import safe_open
    checks=0
    for left,right in zip(result['attempts'],control['attempts']):
        for row in (left['gradients'],right['gradients']):assert sha(row['path'])==row['sha256']
        with safe_open(left['gradients']['path'],framework='pt',device='cpu') as actual,safe_open(right['gradients']['path'],framework='pt',device='cpu') as expected:
            assert set(actual.keys())==set(expected.keys())
            for name in actual.keys():
                x,y=actual.get_tensor(name),expected.get_tensor(name)
                assert x.dtype==y.dtype==torch.bfloat16 and x.shape==y.shape and torch.equal(x.view(torch.int16),y.view(torch.int16))
                checks+=1
    assert checks==len(result['root_anchor_gradient_checks'])==408 and all(c['all_words_exact'] for c in result['root_anchor_gradient_checks'])
    meter=result['encoded_allocator_memory'];assert meter['all_wrappers_and_whole_worker_peak_API_restored'] and len(meter['samples'])==6912
    assert result['peak_Torch_reserved_plus_external_bytes']<=22*2**30
    return dict(source_sha256=sha(__file__),job_sha256=sha(directory/'job.json'),result_sha256=sha(directory/'worker/result.json'),
        actual_forward_root_hashes_exact=3456,per_document_BF16_gradient_tensors_exact=checks,
        unique_host_pool_bytes=host_bytes,host_pool_bytes_saved=saved,cache_H2D_bytes_by_field=dict(copied),matched_control_environment=environment,
        non_record_allocated_upper_bound_bytes=meter['non_record_allocated_upper_bound_bytes'],
        peak_Torch_reserved_plus_external_bytes=result['peak_Torch_reserved_plus_external_bytes'],
        admitted_for_unhashed_stage_screen=True,full_model_memory_admitted=False,model_integration_admitted=False,
        MFU_qualified=False,training_quality_qualified=False,scope=__doc__)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=readout(args.job_directory)
    with args.output.open('x') as file:file.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
