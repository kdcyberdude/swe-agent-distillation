"""Default-off, metadata-only closure of the retained native TP2 diagnostic."""
import argparse,ast,hashlib,json,os,re,time
from datetime import datetime
from pathlib import Path
from uuid import UUID
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf/research'
P='grpo31-native-TP2-peer-runtime-readout-resume-20261011-'
LABEL='grpo31_native_TP2_peer_probe_resume_20261011_v5'
J=R/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
PAIR=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67']
LIMITS=dict(CPUs=4,GPU_memory_MiB_each=2048,RAM_GiB=4,artifacts_MiB=2,wall_seconds=45)
READ=0;PINS={}
def require(ok,message):
    if not ok:raise ValueError(message)
def raw(path,cap=2**21):
    global READ
    path=Path(path);s=path.stat();require(path==path.resolve() and not path.is_symlink() and 0<s.st_size<=cap,'Canonical capped metadata/source')
    b=path.read_bytes();t=path.stat();require((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)==(t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_ctime_ns),'Stable content identity')
    READ+=len(b);require(READ<=16*2**20,'Metadata+small source16MiB');ref=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());PINS[str(path)]=ref;return b
def read(path):
    d=json.loads(raw(path));require(type(d)is dict,'JSON object');return d
def pinned(ref):
    require(type(ref)is dict and set(ref)=={'path','bytes','sha256'} and Path(ref['path']).is_relative_to(H),'Exact source/root metadata reference')
    d=read(ref['path']);require(PINS[ref['path']]==ref,'Exact retained source/root pin');return d
def cases(row,rank):
    require(row['schema']=='grpo31_native_TP2_peer_probe_result_v1' and row['passed'] is True and row['rank']==row['physical_GPU']==rank and row['UUID']==PAIR[rank],'Exact successful rank/card')
    u=row['actual_device_uuid'];require(u['raw_type']=='torch._C._CUuuid' and 'GPU-'+str(UUID(bytes=bytes(u['raw_bytes'])))==u['normalized']==PAIR[rank] and u['raw_text']==PAIR[rank][4:],'Complete16-byte hardware identity')
    require(row['card']=='NVIDIA GeForce RTX 5090' and row['capability']==dict(access_supported=1,native_atomics_supported=0),'Fresh actual peer flags')
    expected={(dtype,(n,5376),arm) for dtype in ('torch.bfloat16','torch.float32') for n in (1,2,1024) for arm in ('native','nccl_control','ipc_custom_control') if not(n==1024 and arm=='ipc_custom_control')}
    records=row['records'];require(type(records)is list and len(records)==16,'Exactly16 records')
    seen=set()
    for v in records:
        key=(v['dtype'],tuple(v['shape']),v['arm']);require(key in expected and key not in seen,'Unique expected case');seen.add(key)
        backend='PYNCCL' if v['arm']=='nccl_control' or v['shape'][0]==1024 else 'CUSTOM'
        require(v['captured_backend']==backend and v['eager_backends']==[backend]*4,'Observed exact native/control backend')
        require(v['eager_epochs']==v['graph_epochs']==4 and v['unequal_coordinates']==0 and v['producer_event_consumer_wait'] is True,'Changing represented inputs exact and GPU readiness')
        require(type(v['stable_input_pointer'])is int and v['stable_input_pointer']>0 and type(v['stable_graph_output_pointer'])is int and v['stable_graph_output_pointer']>0,'Stable actual graph/input addresses')
    require(seen==expected and row['retirement_after_device_and_peer_join'] is True and row['no_CPU_tensor_transport'] is True and row['diagnostic_only'] is True and row['timing_measured'] is False and row['actor_fit_numerical_quality_fullcycle_qualified'] is False and row['compiled_custom_kernel_primary_source_equivalence_earned'] is False and row['selected_optional_backend_binary_closure_earned'] is None,'Exact limited diagnostic closure')
    return records
def run():
    start=time.monotonic();job=read(J/'job.json');launch=read(J/'launch.json');receipt=read(J/'receipt.json');permit=read(J/'worker/root-permit.json')
    require(job['label']==receipt['label']==permit['job_label']==LABEL and job['gpus']==launch['gpus']==receipt['gpus']==[0,1] and launch['uuids']==PAIR,'Exact historical queue/card joins')
    require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['timed_out'] is False and not receipt.get('resource_violation') and 0<receipt['wall_seconds']<45,'Successful bounded C0')
    command=[v.replace('{output}',str(J/'worker')) for v in job['command']]
    require(command==launch['command']==receipt['command'] and launch['job_sha256']==PINS[str(J/'job.json')]['sha256'] and job['source_sha256']==launch['source_sha256'],'Exact commands/job/current source registry')
    require(permit['schema']=='grpo31_native_TP2_peer_probe_root_permit_v1' and permit['root_authorized'] is True and permit['pair_UUIDs']==PAIR and permit['physical_GPUs']==[0,1] and permit['excluded_GPU']==6 and permit['limits']==LIMITS,'Original root authority scope')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();require(permit['boot_id']==launch['boot_id']==boot,'Same retained current boot')
    issued=permit['issued_unix'];expires=permit['expires_unix'];began=datetime.fromisoformat(launch['started_utc']).timestamp();ended=datetime.fromisoformat(receipt['finished_utc']).timestamp()
    require(0<=issued-began<2 and issued<ended<expires<=issued+105 and permit['torchrun_parent_pid']==launch['pid'] and permit['result_directory']==str(J/'worker') and permit['diagnostic_only'] and permit['no_model'] and permit['no_CPU_tensor_transport'],'Fresh-at-execution bounded parent authority')
    prep=pinned(permit['preparation']);review=pinned(permit['source_review']);libraries=pinned(permit['libraries'])
    for key,name in [('lease','root-active-leases.json'),('owner','root-live-owner.json'),('cost','root-runtime-cost.json')]:
        ref=permit[key];row=read(J/'worker'/name);require(PINS[str(J/'worker'/name)]==ref and row['passed'] is True and row['job_label']==LABEL and row['boot_id']==boot and row['pair_UUIDs']==PAIR and row['limits']==LIMITS and row['run_id']==permit['run_id'] and row['expires_unix']==expires,'Exact executed '+key)
        if key=='lease':require(row['exclusive'] is True and row['active'] is True,'Executed exclusive pair leases')
        if key=='owner':require(row['torchrun_parent_pid']==launch['pid'] and row['torchrun_parent_start_ticks']==permit['torchrun_parent_start_ticks'] and row['inherited_pair_leases_verified'] is True,'Exact executed parent/owner')
    require(review['source_review_passed'] is True and not review['blockers'] and review['reviewed_source_sha256'][permit['worker']['path']]=={k:permit['worker'][k] for k in ('bytes','sha256')},'Independent exact worker source review')
    worker=Path(permit['worker']['path']);worker_raw=raw(worker);require(PINS[str(worker)]==permit['worker'] and job['source_sha256'][str(worker)]==permit['worker']['sha256'],'Executed/current immutable worker pin')
    require(prep['job_label']==LABEL and prep['limits']==LIMITS and prep['pair_UUIDs']==PAIR and all(job['source_sha256'].get(p)==ref['sha256'] for p,ref in prep['source_sha256'].items() if Path(p).is_relative_to(R)) and all(review['reviewed_source_sha256'].get(p)==ref for p,ref in prep['source_sha256'].items()),'Complete local queue and external primary-source root review/PREP joins')
    require(libraries['passed'] is True and libraries['job_label']==LABEL and libraries['boot_id']==boot and set(libraries['libraries'])=={'vllm_C','nccl','cuda_driver'},'Earned retained native hashes')
    for ref in libraries['libraries'].values():
        path=Path(ref['path']);s=path.stat();require(path==path.resolve() and [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]==ref['stat'] and re.fullmatch('[0-9a-f]{64}',ref['sha256']),'Current library4stat joins hash authority without binary reread')
    ranks=[]
    for rank in range(2):
        row=read(J/f'worker/rank{rank}.json');cases(row,rank);require(row['library_authority']==permit['libraries'] and row['native_dispatch_source']==prep['source_sha256'][str(R/'benchmarks/.venv/lib/python3.12/site-packages/vllm/distributed/device_communicators/cuda_communicator.py')],'Exact reported native/library provenance');ranks.append(row)
    peer=read(J/'worker/native-peer-cache/gpu_p2p_access_cache_for_0,1.json');require(peer=={'0->0':True,'0->1':True,'1->0':True,'1->1':True},'Fresh native peer check')
    log=raw(J/'log.txt').decode();transport=[line for line in log.splitlines() if ' via P2P/CUMEM' in line]
    require(any('0[0] -> 1[1]' in v for v in transport) and any('1[1] -> 0[0]' in v for v in transport) and 'Using [\'CUSTOM\', \'PYNCCL\']' in log,'NCCL data transport and installed dispatch evidence')
    queue=read(R/'benchmarks/results/training_perf/gpu_queue/status.json');require(queue['sensing_error'] is None and LABEL not in queue['running']+queue['pending']+queue['orphaned_jobs'],'Exact old job no longer active; other jobs permitted')
    source=raw(R/'benchmarks/training_perf/gpu_queue.py').decode();require(prep['queue_output_recovery']['queue_source']==PINS[str(R/'benchmarks/training_perf/gpu_queue.py')],'Exact retained queue cleanup source')
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='group_processes');ns=dict(Path=Path,os=os)
    exec(compile(ast.get_source_segment(source,node),'actual_queue_group_metadata','exec'),ns);require(ns['group_processes'](launch['pid'])=={},'Exact old process group empty')
    require(not Path('/proc/'+str(launch['pid'])).exists(),'Old launcher PID absent')
    return dict(schema='grpo31_native_TP2_actual_peer_metadata_closure_v1',passed=True,job_label=LABEL,source_preparation=permit['preparation'],executed_worker=permit['worker'],root_permit=PINS[str(J/'worker/root-permit.json')],C0=PINS[str(J/'receipt.json')],expected_cases_per_rank=16,rank_reports=[PINS[str(J/f'worker/rank{n}.json')] for n in range(2)],both_rank_changed_eager_and_graph_epochs_exact=True,pair_UUIDs=PAIR,fresh_access=1,fresh_native_peer_atomics=0,small_native_backend='CUSTOM',large_native_backend='PYNCCL',NCCL_device_transport='P2P/CUMEM in both directions',transport_lines=transport,CPU_socket_and_UDS_scope='Bootstrap/control and exported GPU memory handle exchange; not inference tensor transport',device_and_peer_join_retirement=True,old_process_group_empty=True,old_job_queue_inactive=True,queue_snapshot=PINS[str(R/'benchmarks/results/training_perf/gpu_queue/status.json')],other_jobs_not_required_idle=True,source_and_library_refs_reused_currentstat_no_DSO_rehash=True,evidence=PINS,elapsed_reader_seconds=time.monotonic()-start,read_bytes=READ,qualification=dict(native_exact_two_term_visibility_diagnostic=True,compiled_custom_primary_source_equivalence=False,actor_fit=False,numerical_actor=False,quality=False,whole_cycle=False,performance=False),timing_measured=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--readout',action='store_true');a=p.parse_args()
    if not a.readout:print('DEFAULT_OFF_TP2_METADATA_READOUT_NO_GPU_ACTIONS')
    else:
        out=run();q=H/(P+'result-v1.json');q.open('x').write(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=out['passed'],read_bytes=READ,seconds=out['elapsed_reader_seconds'])))
