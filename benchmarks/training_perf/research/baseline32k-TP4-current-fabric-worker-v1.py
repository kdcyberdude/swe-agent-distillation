"""Default-off private derivative of retained NCCL control; no import-time frameworks."""
import argparse, hashlib, json, os, pathlib, sys, time, traceback
ROOT=pathlib.Path('/home/kd/Desktop/proj/gemma_swe')
ORIGINAL=ROOT/'grpo_workstation_lab/reports/p2p_driver_isolated_NCCL_control_worker_v1.py'
ORIGINAL_SHA='2e3869310c5127f7709109156e766a540b2759ba3467acc86ca08fe0b1fbdf7a'
PHYSICAL=[0,1,2,5]
UUIDS=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
       'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-1738707b-dfa6-96df-839a-a291d4272011']
SMS=[(12,0),(12,0),(8,9),(12,0)]
BF16_BYTES=(10752,21504,677117952)
FP32_BYTES=(21504,43008,65536)
MAX_ALLOC=int(1.5*2**30);MAX_OUTPUT=32*2**20
DEVICE_MARKER='    torch.cuda.set_device(local_rank)\n'
DEVICE_BLOCK="""    assert torch.cuda.device_count() == 4
    torch.set_num_threads(1)
    props = torch.cuda.get_device_properties(local_rank)
    assert str(props.uuid).removeprefix('GPU-').lower() == uuids[local_rank].removeprefix('GPU-').lower()
    assert (props.major,props.minor) == EXPECTED_SMS[local_rank]
    peer = {str(i):bool(torch.cuda.can_device_access_peer(local_rank,i)) for i in range(4) if i!=local_rank}
    assert all(peer.values()), 'Directed capability prerequisite; not NCCL transport proof'
"""
GATHER_BEFORE="""        gathered = [None] * world
        dist.all_gather_object(gathered, {'rank': rank, 'uuid': uuids[local_rank],
                                        'startup_seconds': startup, 'rows': rows,
                                        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                                        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()})
"""
GATHER_AFTER="""        rank_record = dict(rank=rank,uuid=uuids[local_rank],startup_seconds=startup,rows=rows,
            peer_capability=peer,SM=list(EXPECTED_SMS[local_rank]),dtype=DTYPE_NAME,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            torch_version=torch.__version__,nccl_version=list(torch.cuda.nccl.version()))
        assert rank_record['cuda_peak_allocated_bytes'] <= MAX_ALLOC
        RANK_RESULT.update(rank_record)
        gathered = [rank_record]  # All four create-only rank receipts are joined after closure.
"""

def changes(dtype):
    assert dtype in ('BF16','FP32');bytes_=2 if dtype=='BF16' else 4
    pairs=[('len(uuids) not in (2, 6)','len(uuids) != 4'),
      ('datetime.timedelta(seconds=30)','datetime.timedelta(seconds=15)'),
      ('shard = max(1, requested_bytes // (2 * world))',f'shard = max(1, requested_bytes // ({bytes_} * world))'),
      ('source.fill_(rank + 1)','source.fill_((rank + 1) * (repetition + 1))\n                    expected_sum = world * (world + 1) // 2 * (repetition + 1)'),
      ("'actual_global_buffer_bytes': total * 2",f"'actual_global_buffer_bytes': total * {bytes_}"),
      ("'source_bytes_each_rank': source.numel() * 2",f"'source_bytes_each_rank': source.numel() * {bytes_}"),
      ("'integer_exact_BF16_pattern_passes': 7","'exact_integer_pattern_passes': 7"),
      ("'status': 'synthetic_control_pass'","'status': 'rank_local_synthetic_control_pass'"),
      (GATHER_BEFORE,GATHER_AFTER)]
    if dtype=='FP32':pairs.append(('dtype=torch.bfloat16','dtype=torch.float32'))
    return pairs

def transform(source,dtype):
    changed=source
    for before,after in changes(dtype):
        count=5 if before=='dtype=torch.bfloat16' else 1
        assert changed.count(before)==count,(before,changed.count(before))
        changed=changed.replace(before,after)
    assert changed.count(DEVICE_MARKER)==1
    changed=changed.replace(DEVICE_MARKER,DEVICE_MARKER+DEVICE_BLOCK,1)
    inverse=changed.replace(DEVICE_MARKER+DEVICE_BLOCK,DEVICE_MARKER,1)
    for before,after in reversed(changes(dtype)):inverse=inverse.replace(after,before)
    assert inverse==source
    compile(changed,'<private NCCL exact control derivative>','exec',dont_inherit=True)
    return changed

def validate(plan,rank,boot,now):
    assert plan['root_authorized_once'] and plan['source_review_passed'] and plan['dispatch_allowed']
    assert plan['boot_id']==boot and 0<=now-plan['issued_unix']<=80 and now<plan['expires_unix']<=plan['issued_unix']+120
    assert plan['physical_GPUs']==PHYSICAL and plan['GPU_UUIDs']==UUIDS and plan['excluded_GPU']==6
    assert plan['consumer_seconds']==60 and plan['parent_seconds']==80 and plan['queue_seconds']==90
    assert 0<=rank<4 and plan['diagnostic_only'] and plan['no_model'] and plan['no_CPU_tensor_transport']

def run(args):
    rank=int(os.environ['RANK']);raw=args.plan.read_bytes();plan=json.loads(raw);now=time.time()
    assert hashlib.sha256(raw).hexdigest()==os.environ['BASELINE32K_FABRIC_PLAN_SHA256']
    validate(plan,rank,pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip(),now)
    assert os.environ['WORLD_SIZE']==os.environ['LOCAL_WORLD_SIZE']=='4' and os.environ['LOCAL_RANK']==str(rank)
    assert os.environ['CUDA_VISIBLE_DEVICES']==','.join(UUIDS)
    assert set(os.sched_getaffinity(0))==set(plan['actual_CPU_ids']) and len(plan['actual_CPU_ids'])==4
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    assert os.environ['NCCL_DEBUG']=='INFO' and os.environ['NCCL_DEBUG_SUBSYS']=='INIT,GRAPH,P2P'
    assert os.environ['NCCL_DEBUG_FILE']==str(args.output/'nccl.%h.%p.log')
    assert not any(k in os.environ for k in ('NCCL_P2P_DISABLE','NCCL_SHM_DISABLE','NCCL_ALGO','NCCL_PROTO'))
    assert set(plan['container_source_sha256'])=={'/input/probe.py','/input/original-nccl-control-v1.py'}
    for path,digest in plan['container_source_sha256'].items():assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()==digest
    assert plan['worker_sha256']==hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    original=pathlib.Path('/input/original-nccl-control-v1.py')
    assert hashlib.sha256(original.read_bytes()).hexdigest()==ORIGINAL_SHA
    text=original.read_text();started=time.monotonic();args.output.mkdir(exist_ok=True)
    output=args.output/f'rank{rank}.json';assert not output.exists()
    report={'schema':1,'rank':rank,'closed':False,'passed':False,'per_dtype':[],
      'physical_GPUs':PHYSICAL,'UUIDs':UUIDS,'boot_id':plan['boot_id'],'transport_qualified':None,
      'scope':'GPU-produced changing integer collective operands only; CPU booleans/metadata verification, not training payload relay.'}
    try:
        for dtype,sizes in (('BF16',BF16_BYTES),('FP32',FP32_BYTES)):
            assert time.monotonic()-started<55
            row={};report['per_dtype'].append(row)
            scope={'__name__':'private_NCCL_TP4_'+dtype,'__file__':str(original),'__builtins__':__builtins__,
                   'EXPECTED_SMS':SMS,'DTYPE_NAME':dtype,'RANK_RESULT':row,'MAX_ALLOC':MAX_ALLOC}
            exec(compile(transform(text,dtype),str(original)+':private-'+dtype,'exec'),scope)
            scope['SIZES']=sizes;scope['SPEC']={**scope['SPEC'],'collectives':['all_reduce'],
              'requested_global_buffer_bytes':list(sizes),'ROOT_external_lifetime_limit_seconds':60,
              'ROOT_external_GPU_budget_GiB_each':1.5,'ROOT_external_host_memory_budget_GiB':8,
              'scope':'TP4 current-boot synthetic CUDA allreduce; same BF16hidden sizes, no model or MFU claim.'}
            argv=sys.argv;sys.argv=[str(original),'--execute','--expected-uuids',','.join(UUIDS),'--p2p-control','default']
            try:scope['main']()
            finally:sys.argv=argv
            assert len(row['rows'])==3 and all(x['exact_integer_pattern_passes']==7 for x in row['rows'])
        report['passed']=True
    except BaseException as error:
        report.update(error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-8192:])
    finally:
        report.update(closed=True,seconds=time.monotonic()-started,worker_sha256=plan['worker_sha256'])
        raw=json.dumps(report,indent=2)+'\n';assert len(raw.encode())<MAX_OUTPUT
        output.write_text(raw)
    return 0 if report['passed'] else 1

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=pathlib.Path);parser.add_argument('--output',type=pathlib.Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"framework_GPU_Docker_queue_calls":0}')
    else:
        assert args.plan and args.output
        raise SystemExit(run(args))
