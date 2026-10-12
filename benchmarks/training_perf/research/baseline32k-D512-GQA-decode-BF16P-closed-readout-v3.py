"""Closed-only CPU reader. Does not open worker data before a final queue receipt."""
import argparse, datetime, hashlib, json, pathlib, statistics

HERE=pathlib.Path(__file__).resolve().parent
JOBS=HERE.parents[1]/'results/training_perf/gpu_queue/jobs'
PREFIX='baseline32k-D512-GQA-decode-BF16P-'
MAX_METADATA=32*2**20
CANDIDATE_SHA='493e64d5df7c05858dd82fa5668c9b843f6481d641bbc331445ea3f0d5a38a43'

def stable(path):
    before=path.stat();identity=(before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)
    assert before.st_size<=MAX_METADATA, 'Metadata exceeds bound'
    raw=path.read_bytes();after=path.stat()
    assert identity==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns), 'Closed evidence changed'
    return raw,{'path':str(path),'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'stable_stat':True}

def read_json(path):
    raw,ref=stable(path);return json.loads(raw),ref

def log_tail(path):
    if not path.exists():return None
    before=path.stat();count=min(16384,before.st_size)
    with path.open('rb') as file:file.seek(before.st_size-count);raw=file.read(count)
    after=path.stat();assert (before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    return {'path':str(path),'full_bytes':before.st_size,'tail_bytes':len(raw),'text':raw.decode(errors='replace'),
            'full_content_hash':None,'scope':'Finalized bounded tail only; no compiler error discarded.'}

def timing_summary(value):
    if not value:return None
    result={'scope':value.get('scope'),'raw':value}
    for key in ('CUDA_event_ms','synchronized_host_ms'):
        samples=value.get(key)
        if samples:result[key]={'n':len(samples),'median':statistics.median(samples),'minimum':min(samples),'maximum':max(samples)}
    return result

def read_job(job,sm):
    # Existence of receipt is the only live-state read. No polling or worker peek.
    if not (job/'receipt.json').exists():return {'status':'NOT_CLOSED_YET','expected_SM':sm,'job_path':str(job),'operation':None}
    receipt,rref=read_json(job/'receipt.json')
    assert 'finished_utc' in receipt and 'exit_code' in receipt and receipt['label']==job.name
    queued,jref=read_json(job/'job.json');launch,lref=read_json(job/'launch.json')
    assert launch['job_sha256']==jref['sha256'] and queued['source_sha256']==launch['source_sha256']
    assert queued['label']==receipt['label'] and queued['gpus']==receipt['gpus']==launch['gpus']
    command=receipt['command'];ap_path=pathlib.Path(command[command.index('--admission')+1])
    ap,aref=read_json(ap_path)
    assert queued['source_sha256'][str(ap_path)]==aref['sha256']
    assert ap['expected_sm']==sm and queued['gpus']==[ap['GPU_index']] and ap['queue_label']==job.name
    assert launch['uuids']==[ap['GPU_UUID']] and launch['boot_id']==ap['boot_id']
    assert all(queued['source_sha256'][p]==d for p,d in ap['source_sha256'].items())
    source_refs=[]
    for suffix in ('candidate-v3.py','controller-v3.py','PREP-v3.json','CPUproof-v3.json','controller-CPUproof-v3.json'):
        path=HERE/(PREFIX+suffix)
        if path.exists():
            raw,ref=stable(path);pin=ap['source_sha256'].get(str(path));ref['admission_pin']=pin
            if pin is not None:assert pin==ref['sha256']
            source_refs.append(ref)
    candidate=next(x for x in source_refs if x['path'].endswith('candidate-v3.py'))
    assert candidate['sha256']==CANDIDATE_SHA
    row={'status':'CLOSED_QUEUE','expected_SM':sm,'job_path':str(job),'evidence':[rref,jref,lref,aref],
      'source_evidence':source_refs,'queue':receipt,
      'allocation':{k:launch.get(k) for k in ('gpus','uuids','cores','boot_id','loaded_driver')},
      'joins':{'queue_source_launch_admission':True},'qualified_operation':False,'provisional_performance':False}
    output=job/'worker';parent_path=output/'controller.json'
    if not parent_path.exists():
        row.update(status='CLOSED_NO_CONTROLLER',first_error='No closed controller receipt; startup and cleanup unknown',
                   logs=[log_tail(job/'log.txt')]);return row
    parent,pref=read_json(parent_path);assert parent.get('closed') is True
    row['evidence'].append(pref);row['controller']=parent
    result_path=output/'probe/result.json'
    if not result_path.exists():
        row.update(status='CLOSED_NO_OPERATION_RESULT',first_error=parent.get('error') or 'Operation result not published',
          logs=[log_tail(output/'consumer.log'),log_tail(job/'log.txt')]);return row
    result,oref=read_json(result_path);assert result.get('closed') is True
    assert result['source_sha256']==CANDIDATE_SHA
    if result.get('SM') is not None:assert result['SM']==[int(x) for x in sm.split('.')]
    row['evidence'].append(oref)
    # Retain every original case field including failures, metrics and compiler data.
    cases=[]
    for original in result.get('cases',[]):
        case={'raw':original,'passed':original.get('passed') is True,'compiler_resources':original.get('compiler_resources')}
        times=original.get('timings')
        case['timing_summary']=None if not times else {'candidate':timing_summary(times.get('candidate')),
          'native':timing_summary(times.get('native')),'comparable_invocation':times.get('comparable_invocation') is True,
          'qualification':'Provisional warmed operation timing; concurrent diagnostics do not qualify isolated best performance.'}
        if times and not times.get('comparable_invocation'):
            case['noncomparison']='Large32K native four group-streamed calls versus one whole-query candidate. No whole-invocation speedup calculated.'
        cases.append(case)
    declared=(32*2**20,2*2**30,120)
    files=[];total=0
    for file in output.rglob('*'):
        if file.is_file() and not file.is_symlink():
            stat=file.stat();total+=stat.st_size;files.append({'path':str(file),'bytes':stat.st_size})
    actual_peak=result.get('max_Torch_allocated_bytes')
    passed=bool(result.get('passed') and parent.get('passed') and receipt['exit_code']==0 and
      parent.get('owned_consumer_removed') is True and len(cases)==10 and all(c['passed'] for c in cases) and
      actual_peak is not None and actual_peak<=declared[1] and total<=declared[0])
    # No failure is changed into a passing result because some later case passed.
    row.update(status='CLOSED_OPERATION_RESULT',operation=result,cases=cases,qualified_operation=passed,
      failed_case_indices=[i for i,c in enumerate(cases) if not c['passed']],
      first_error=result.get('error') or parent.get('error') or parent.get('cleanup_error'),
      provisional_performance=any(c['timing_summary'] is not None for c in cases),
      limits={'declared_output_bytes':declared[0],'declared_GPU_allocated_bytes':declared[1],'declared_consumer_seconds':declared[2],
        'retained_output_bytes':total,'actual_peak_allocated_bytes':actual_peak,'actual_reserved_bytes':result.get('max_Torch_reserved_bytes'),
        'entire_GPU_memory':None,'private_tmp_cache_bytes':None,'files':files},
      cache_layout={'input_source_contract':'Source-guarded token-major or BHND/capacity-prefix views; actual fixture strides retained in rawKV_layout. Modelcachelayout stillunknown.',
        'actual_retained_stride_values':None,
        'source_guards':'BF16, inference/noGrad, Q1, groupfactor8, sameGPU, boolmask, actualSM89or120',
        'compiler_resources':'Case-level sharedBytes/registers/spills where published; missing remains unknown.',
        'hardware_DRAM_transactions':None,'inter_GPU_wire':None},
      retained_worker_actual_UUID=result.get('actual_UUID'),
      logs=[log_tail(output/'consumer.log'),log_tail(job/'log.txt')] if not passed else [])
    return row

def main(args):
    rows=[read_job(args.job_sm120,'12.0'),read_job(args.job_sm89,'8.9')]
    if any(x['status']=='NOT_CLOSED_YET' for x in rows):
        print(json.dumps({'ready':True,'both_jobs_closed':False,'statuses':[x['status'] for x in rows],
          'output_written':False,'note':'No partial readout published; invoke again after final receipts.'}));return 2
    assert not args.output.exists(), 'Append-only output exists'
    report={'schema':'baseline32k_D512_GQA_decode_BF16P_joint_closed_readout_v3','created_UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),
      'reader_sha256':hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),'CPU_only':True,
      'framework_GPU_Docker_queue_calls':0,'jobs':rows,'both_jobs_closed':True,
      'both_architecture_operation_screens_qualified':all(x.get('qualified_operation') is True for x in rows),
      'scope':'Actual architecture-specific inference primitive results. Every failure/control preserved. Timing remains provisional; no GRPO/MFU or bandwidth claim.',
      'held_unknown':dict.fromkeys(('isolated_speedup','DRAM_utilization','PCIe_wire_bandwidth','board_energy','useful_MFU','training_quality','whole_GRPO_gain')),}
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'output':str(args.output),'both_jobs_closed':True,'both_operation_screens_qualified':report['both_architecture_operation_screens_qualified']}))
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-sm120',type=pathlib.Path,default=JOBS/(PREFIX+'GPU1-v3'))
    parser.add_argument('--job-sm89',type=pathlib.Path,default=JOBS/(PREFIX+'GPU3-v3'))
    parser.add_argument('--output',type=pathlib.Path,required=True)
    raise SystemExit(main(parser.parse_args()))
