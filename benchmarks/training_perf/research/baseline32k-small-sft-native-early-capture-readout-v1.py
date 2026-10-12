"""Closed compact metadata reader. No tensor, framework, authority or GPU reads."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-native-early-capture-v2'
OUTPUT=HERE/'baseline32k-small-sft-native-early-capture-readout-v1.json'

def read(path):
    path=Path(path);before=path.stat()
    assert before.st_size<=2**20,'Compact closed metadata only'
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(
        after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns),'Stable closed record'
    return json.loads(raw),dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def run():
    receipt,receipt_ref=read(JOB/'receipt.json')
    assert isinstance(receipt.get('exit_code'),int),'Actual outer receipt must be closed'
    prep,prep_ref=read(HERE/'baseline32k-small-sft-native-early-capture-PREP-v2.json')
    job,job_ref=read(JOB/'job.json');refs=[receipt_ref,prep_ref,job_ref];rows=[];errors=[]
    summary=None
    if (JOB/'worker/summary.json').exists():summary,ref=read(JOB/'worker/summary.json');refs.append(ref)
    for rank in range(6):
        path=JOB/'worker'/f'rank{rank}.json'
        if not path.exists():rows.append(dict(rank=rank,result_missing=True));continue
        result,ref=read(path);refs.append(ref)
        entries=result.get('rows') or [];row=entries[0] if entries else {}
        rows.append(dict(rank=rank,result_missing=False,preclip=row.get('preclip'),
            finite_gradient_count=row.get('finite_gradient_count'),optimizer_step=row.get('optimizer_step'),
            initial_adapter_sha256=row.get('initial_adapter_sha256'),gradient_sha256=row.get('gradient_sha256'),
            adapter_grad_norm=row.get('adapter_grad_norm'),global_loss_contribution=row.get('global_loss_contribution'),
            original_native_full_forward_backward_complete=result.get('original_native_full_forward_backward_complete'),
            all6_preclip_frontier_complete=result.get('all6_preclip_frontier_complete'),
            cleanup_complete=result.get('cleanup_complete'),capture_complete=result.get('capture_complete'),
            capture_errors=result.get('capture_errors'),restoration_errors=result.get('restoration_errors'),
            clip_calls=result.get('clip_calls'),Adam_calls=result.get('Adam_calls'),reset_copies=result.get('reset_copies')))
        for name in (f'rank{rank}.baseline-failure.json',f'rank{rank}.boot.json',f'rank{rank}.leases.json'):
            path=JOB/'worker'/name
            if path.exists():value,ref=read(path);refs.append(ref)
            if path.exists() and 'failure' in name:errors.append(dict(rank=rank,type=value.get('type'),message=value.get('message')))
    archive=None;manifest=JOB/'worker/native-early/metadata.json'
    if manifest.exists():archive,ref=read(manifest);refs.append(ref)
    all6_frontier=len(rows)==6 and all(not r['result_missing'] and r['preclip'] is True
        and r['finite_gradient_count']==100 and r['original_native_full_forward_backward_complete'] is True
        and r['all6_preclip_frontier_complete'] is True for r in rows)
    all6_cleanup=all6_frontier and all(r['cleanup_complete'] is True and r['restoration_errors']==[] for r in rows)
    zero_steps=all6_frontier and all(r['optimizer_step']==r['clip_calls']==r['Adam_calls']==r['reset_copies']==0 for r in rows)
    same_initial=all6_frontier and all(r['initial_adapter_sha256']==prep['baseline']['initial_adapter_sha256'][r['rank']] for r in rows)
    files={};metadata_join=False;mask=None;call=None;anchors=None
    if archive:
        call=archive.get('layer1');anchors=archive.get('layer33')
        for name,cap in [('operands',prep['cost']['fixture_max_bytes']),('mask-rows',prep['cost']['mask_max_bytes']),
            ('anchors',prep['cost']['anchors_max_bytes'])]:
            value=archive['files'][name];path=Path(value['path']);stat=path.stat()
            files[name]=dict(value,actual_size_matches=stat.st_size==value['bytes'],byte_cap_pass=stat.st_size<=cap,
                payload_independently_read_or_hashed=False)
        metadata_join=bool(call and anchors and archive.get('inputs_sha256')==prep['inputs_sha256']
            and archive.get('source_sha256')==prep['source_sha256']
            and call['rank']==anchors['rank']==2 and call['layer']==1 and anchors['layer']==33
            and call['repetition']==anchors['repetition']==0
            and call['actual_initial_adapter_sha256']==anchors['initial_adapter_sha256']==prep['baseline']['initial_adapter_sha256'][2])
        mask=dict(actual_call=call['actual_mask'],actual_rows=call['actual_mask_row_indices'],
            producer=call['producer'],producer_object_matches_passed=call['producer_object_matches_passed'],
            effective_HF_SDPA_is_causal=call['effective_HF_SDPA_is_causal'],scale=call['scale'],dropout=call['dropout'],
            q_length=call['q_length'],kv_length=call['kv_length'],full_mask_equivalence='UNKNOWN',
            values_independently_compared=False)
    source_join=job.get('source_sha256',{}).get(str(HERE/'baseline32k-small-sft-native-early-capture-PREP-v2.json'))==prep_ref['sha256']
    complete=bool(receipt['exit_code']==0 and summary and summary.get('native_capture_complete') is True
        and all6_cleanup and zero_steps and same_initial and metadata_join and source_join
        and all(r['capture_complete'] is True and r['capture_errors']==[] for r in rows)
        and all(f['actual_size_matches'] and f['byte_cap_pass'] for f in files.values()))
    result=dict(schema='baseline32k_small_SFT_native_early_capture_readout_v1',metadata_capture_complete=complete,
        actual_outer_exit_code=receipt['exit_code'],actual_outer_receipt=receipt_ref,summary=summary,per_rank=rows,
        native_all6_preclip_frontier_complete=all6_frontier,native_all6_cleanup_complete=all6_cleanup,
        zero_clip_Adam_reset_verified=zero_steps,initial_checkpoint_metadata_join=same_initial,
        actual_archive_metadata_join=metadata_join,queue_PREP_source_join=source_join,
        actual_archive=files,actual_mask=mask,actual_call=call,actual_anchor_metadata=anchors,
        native_incoming_finite_reported=archive.get('incoming_finite') if archive else None,
        native_incoming_nonzero_reported=archive.get('incoming_nonzero') if archive else None,
        errors=errors,evidence=refs,reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        tensor_payload_reads=0,framework_or_GPU_calls=0,fixture_value_qualification='UNKNOWN',first_local_mismatch='UNKNOWN',
        base_weight_scope='Original local native loader and root current-model admission. No independent base-weight/fixture payload verification by this reader.',
        whole_job_timing_qualification=False,numerical_qualified=False,training_quality_qualified=False,useful_MFU=None)
    with OUTPUT.open('x') as file:json.dump(result,file,indent=2,allow_nan=False);file.write('\n')
    print(json.dumps(dict(metadata_capture_complete=complete,exit_code=receipt['exit_code'],all6_frontier=all6_frontier,
        cleanup=all6_cleanup,zero_steps=zero_steps,archive_exists=bool(archive),tensor_payload_reads=0,readout=str(OUTPUT))))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--read-closed',action='store_true')
    if parser.parse_args().read_closed:run()
    else:print('{"default_off":true,"tensor_payload_reads":0,"GPU_calls":0}')
