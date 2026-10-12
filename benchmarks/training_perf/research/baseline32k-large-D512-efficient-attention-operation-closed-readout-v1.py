"""CPU-only readout of CLOSED D512 offset operations; no GPU or source execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-D512-efficient-attention-operation-'
MAX_METADATA_BYTES=32*2**20


def signature(path):
    s=path.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def closed_json(path):
    before=signature(path)
    assert before[2]<=MAX_METADATA_BYTES, 'Metadata bound exceeded: '+str(path)
    raw=path.read_bytes()
    assert signature(path)==before, 'Retained metadata changed during read: '+str(path)
    data=json.loads(raw)
    return data,dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat_stable=True)


def tail(path):
    if not path.exists():return None
    before=signature(path)
    with path.open('rb') as file:
        file.seek(max(0,before[2]-16384))
        raw=file.read(16384)
    assert signature(path)==before
    return dict(path=str(path),file_bytes=before[2],tail_bytes=len(raw),
                tail_utf8=raw.decode(errors='replace'),full_content_sha256=None,
                scope='Closed bounded log tail, not a full-log hash.')


def read_job(job, expected_sm):
    job=job.resolve()
    receipt=job/'receipt.json'
    if not receipt.exists():
        return dict(architecture=expected_sm,status='NOT_CLOSED_YET',job_path=str(job),
                    result=None,qualification='Unknown; no worker/controller output read before queue closure.')
    q,qref=closed_json(receipt)
    assert 'finished_utc' in q and 'exit_code' in q and q['label']==job.name
    queued,jref=closed_json(job/'job.json')
    launch,lref=closed_json(job/'launch.json')
    assert launch['job_sha256']==jref['sha256']
    assert launch['source_sha256']==queued['source_sha256']
    assert queued['label']==q['label'] and queued['gpus']==q['gpus']==launch['gpus']
    output=job/'worker'
    controller_path=output/'controller.json'
    evidence=[qref,jref,lref]
    if not controller_path.exists():
        return dict(architecture=expected_sm,status='CLOSED_NO_CONTROLLER_RECEIPT',
            queue_exit=q['exit_code'],queue_reason=q['reason'],queue_timed_out=q['timed_out'],
            queue_wall_seconds=q['wall_seconds'],evidence=evidence,
            first_error='Controller did not publish its closed receipt; actual startup/cleanup unknown.',
            result=None,logs=[tail(job/'log.txt')],qualification='No numerical or cleanup qualification.')
    parent,pref=closed_json(controller_path)
    assert parent.get('closed') is True, 'Queue closed but controller receipt is not closed'
    evidence.append(pref)
    command=q['command'];ap_path=Path(command[command.index('--admission')+1])
    admission,aref=closed_json(ap_path)
    assert queued['source_sha256'][str(ap_path)]==aref['sha256']
    assert admission['expected_sm']==expected_sm
    assert launch['uuids']==[admission['GPU_UUID']] and launch['boot_id']==admission['boot_id']
    assert queued['gpus']==[admission['GPU_index']]
    assert all(queued['source_sha256'][path]==digest for path,digest in admission['source_sha256'].items())
    evidence.append(aref)
    retained_source=[]
    for suffix in ('worker-v1.py','controller-v1.py','PREP-v1.json','CPUproof-v1.json',
                   'controller-CPUproof-v1.json','independent-review-v1.json'):
        path=HERE/(PREFIX+suffix)
        if not path.exists():continue
        data,ref=closed_json(path) if path.suffix=='.json' else (None,None)
        if ref is None:
            before=signature(path);raw=path.read_bytes();assert signature(path)==before
            ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),stat_stable=True)
        expected=admission['source_sha256'].get(str(path))
        ref['admission_pin']=expected;ref['matches_admission_pin']=expected==ref['sha256'] if expected else None
        if expected is not None:assert expected==ref['sha256']
        retained_source.append(ref)
    common=dict(architecture=expected_sm,job_path=str(job),queue_label=q['label'],queue_exit=q['exit_code'],
        queue_reason=q['reason'],queue_timed_out=q['timed_out'],queue_wall_seconds=q['wall_seconds'],
        queue_source_launch_join=True,admission_source_launch_join=True,
        parent_passed=parent['passed'],parent_closed=parent['closed'],parent_seconds=parent['seconds'],
        parent_error=parent.get('error'),cleanup_error=parent.get('cleanup_error'),
        owned_consumer_removed=parent.get('owned_consumer_removed'),owned_container_id=parent.get('owned_container_id'),
        ingress=parent.get('ingress'),copied_runtime_before_create=parent.get('copied_runtime_before_create'),
        copied_runtime_before_start=parent.get('copied_runtime_before_start'),
        source_evidence=retained_source,evidence=evidence,
        allocation=dict(physical_GPU_indices=launch['gpus'],UUIDs=launch['uuids'],CPU_ids=launch['cores'],
                        boot_id=launch['boot_id'],loaded_driver=launch.get('loaded_driver')))
    result_path=output/'probe/result.json'
    if not result_path.exists():
        common.update(status='CLOSED_NO_OPERATION_RESULT',result=None,
            first_error=parent.get('error') or 'Operation ended before durable result publication',
            logs=[tail(output/'consumer.log'),tail(job/'log.txt')],
            qualification='No native output/gradient/numerical result; no reference fallback invented.')
        return common
    result,rref=closed_json(result_path)
    assert result.get('closed') is True, 'Operation result is not closed'
    assert result['expected_SM']==result['actual_SM']==[int(x) for x in expected_sm.split('.')]
    assert result['expected_UUID']==admission['GPU_UUID']
    assert result['actual_UUID'].removeprefix('GPU-').lower()==admission['GPU_UUID'].removeprefix('GPU-').lower()
    worker_ref=next(x for x in retained_source if x['path'].endswith('worker-v1.py'))
    assert result['source_sha256']==worker_ref['sha256']
    if 'exit_code' in parent:assert parent['exit_code']==q['exit_code']
    if parent['passed']:
        assert q['exit_code']==0 and result['passed'] and parent.get('owned_consumer_removed') is True
        assert {x['name'] for x in result['cases']}=={'cached_single_query','offset_padding','two_row_offset_padding'}
        assert all(x['passed'] and len(x['errors'])==4 for x in result['cases'])
        assert result['reference_sanity']['passed'] and result['repeat']['passed']
    evidence.append(rref)
    cases=[]
    for row in result['cases']:
        metrics=row.get('errors')
        named=dict(zip(('Y','dQ','dK','dV'),metrics)) if metrics is not None else None
        cases.append(dict(name=row['name'],batch=row['batch'],Q=row['Q'],K=row['K'],
            query_absolute_start=row['query_offset'],valid_key_range=[row['valid_key_start'],row['valid_key_end']],
            passed=row['passed'],errors=named,
            original_KV_gradient_shapes=row.get('original_KV_gradient_shapes'),
            grouped_KV_backward_sum_errors=row.get('explicit_repeat_backward_sum_errors'),
            mask_shape=row.get('mask_shape'),mask_dtype=row.get('mask_dtype'),
            query_shape=row.get('query_shape'),key_shape=row.get('key_shape'),
            query_stride=row.get('query_stride'),key_stride=row.get('key_stride'),
            forced_backend=row.get('forced_backend'),backward_node_type=row.get('backward_node_type'),
            host_diagnostic_seconds=row.get('seconds'),timing_scope=row.get('timing_scope'),
            error=row.get('error'),math_reference_max_score_elements=row.get('math_reference_max_score_elements')))
    file_metadata=[];total=0
    for file in output.rglob('*'):
        try:s=file.lstat()
        except FileNotFoundError:raise AssertionError('Closed output changed during inventory')
        if file.is_file() and not file.is_symlink():
            total+=s.st_size;file_metadata.append(dict(path=str(file),bytes=s.st_size))
    common.update(status='CLOSED_OPERATION_RESULT',result_passed=result['passed'],
        operation_error=result.get('error'),operation_traceback=result.get('traceback'),
        actual_SM=result['actual_SM'],actual_UUID=result['actual_UUID'],torch_version=result['torch_version'],
        device_name=result['device_name'],operation_seconds=result['seconds'],contract=result['contract'],
        reference_sanity=result.get('reference_sanity'),repeat=result.get('repeat'),cases=cases,
        failed_case_names=[x['name'] for x in cases if not x['passed']],
        memory=dict(actual_peak_Torch_allocated_bytes=result['max_Torch_allocated_bytes'],
            actual_peak_Torch_reserved_bytes=result['max_Torch_reserved_bytes'],
            declared_maximum_GPU_allocated_bytes=result['bounds']['maximum_GPU_allocated_bytes'],
            entire_device_usage=None,model_memory_fit=None),
        retained_output=dict(regular_file_bytes=total,declared_maximum_bytes=result['bounds']['maximum_output_bytes'],
            monitor_is_filesystem_quota=False,files=file_metadata),
        qualified_primitive_result=bool(result['passed'] and parent['passed'] and q['exit_code']==0 and
                                        parent.get('owned_consumer_removed') is True and total<=result['bounds']['maximum_output_bytes'] and
                                        result['max_Torch_allocated_bytes']<=result['bounds']['maximum_GPU_allocated_bytes']),
        first_error=result.get('error') or parent.get('error'),
        qualification='Only these represented primitive cases and architecture; no wholemodel/quality/sustained/performance promotion.',
        logs=[tail(output/'consumer.log')] if not result['passed'] or not parent['passed'] else [])
    return common


def main(args):
    # No live operation output is touched until its queue receipt exists.
    rows=[read_job(args.job_sm120,'12.0'),read_job(args.job_sm89,'8.9')]
    prep,pref=closed_json(HERE/(PREFIX+'PREP-v1.json'))
    report=dict(schema='baseline32k_large_D512_efficient_joint_closed_readout_v1',
        created_UTC=datetime.now(timezone.utc).isoformat(),reader_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        CPU_only=True,framework_GPU_Docker_queue_calls=0,architectures=rows,
        both_jobs_closed=all(x['status'].startswith('CLOSED_') for x in rows),
        both_new_primitive_screens_qualified=all(x.get('qualified_primitive_result') is True for x in rows),
        retained_controls=prep['retained_controls'],PREP_evidence=pref,
        comparison_scope='Architecture-specific operation checks. Diagnostic times are not speed comparisons; each original failure/control remains retained.',
        held=dict(training_quality=None,wholemodel_numerics=None,fullcontext_training_fit=None,
                  useful_MFU=None,DRAM_bandwidth=None,PCIe_wire_bandwidth=None,board_energy=None,
                  sustained_completecycle_qualification=None,performance_speedup=None),
        no_training_rerun_for_reporting=True)
    assert not args.output.exists(), 'Append-only readout output already exists'
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output),both_jobs_closed=report['both_jobs_closed'],
                          both_primitive_screens_qualified=report['both_new_primitive_screens_qualified'])))
    return 0 if report['both_jobs_closed'] else 2


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-sm120',type=Path,required=True)
    parser.add_argument('--job-sm89',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    raise SystemExit(main(parser.parse_args()))
