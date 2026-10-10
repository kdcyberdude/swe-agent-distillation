"""Default-off, root-authorized post-C0 source/runtime/saved-state pipeline."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-ten-minute-sustained-resume-20261010-'
LABEL='sft31_current_ten_minute_sustained_resume_20261010_v3'
BODY='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e'
QUAL=dict.fromkeys(('numerical','pilot','performance','broader_quality','sustained_MFU','time_to_equivalent_quality','hardware_limit'),False)
COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,
      'source_archive_and_helper_metadata_bytes':128*2**20,'max_single_source_bytes':16*2**20,
      'runtime_metadata_bytes':128*2**20,'finite_metadata_bytes':128*2**20,
      'finite_payload_bytes':351104240,'report_bytes':2*2**20,'GPU_calls':0}
RUNTIME_COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,
      'metadata_source_bytes':128*2**20,'tensor_payload_bytes':0,'report_bytes':2*2**20}
FINITE_COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,
      'metadata_source_bytes':128*2**20,'payload_hard_bytes':351104240,
      'stream_chunk_bytes':2**20,'report_bytes':2*2**20,'GPU_calls':0}
PINS={
 'runtime':{'path':str(H/(P+'runtime-reader-v5.py')),'bytes':25214,'sha256':'cad06fa5a794eece013851ed2bbaa080b34f7b4267c359cdee45ce8089883a58'},
 'finite':{'path':str(H/(P+'state-finite-reader-v3.py')),'bytes':9180,'sha256':'45a9b2f541068a388755de9e8f2ad36d8ccd3ce8e852c7bb5ffb79d5efe6d494'},
 'lease':{'path':str(H/'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),'bytes':25120,'sha256':'3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181'},
 'state':{'path':str(H/'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),'bytes':24635,'sha256':'9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59'},
 'finite_provider':{'path':str(H/'sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py'),'bytes':24547,'sha256':'d15f8394ed1778241005d5c6c17dd237a6a8ef1ec7fc550fff79be98b0abf937'}}

def require(ok,message):
    if not ok:raise ValueError(message)

def timestamp():return datetime.now(timezone.utc).isoformat()

def stat(path):
    s=Path(path).stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)

class Reads:
    def __init__(self):self.bytes=0;self.cache={};self.pins={}
    def count(self,n):
        self.bytes+=n;require(self.bytes<=COST['source_archive_and_helper_metadata_bytes'],'128MiB source/archive plus helper metadata budget')
    def digest(self,path):
        path=Path(path).resolve();before=stat(path)
        require(path.is_relative_to(ROOT) and before[2]<=COST['max_single_source_bytes']
          and path.suffix not in ('.safetensors','.pt','.pth','.bin'),'Pinned source/metadata only,16MiB per file; no model payload')
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(2**20),b''):self.count(len(block));digest.update(block)
        require(stat(path)==before,'Stable source/archive identity')
        return {'path':str(path),'bytes':before[2],'sha256':digest.hexdigest()}
    def read(self,path,expected=None):
        path=Path(path).resolve();key=str(path)
        require(path.suffix=='.json' and path.is_relative_to(ROOT),'Named JSON only')
        if key not in self.cache:
            before=stat(path);require(before[2]<=COST['max_single_source_bytes'],'Bounded helper JSON')
            data=path.read_bytes();self.count(len(data));require(stat(path)==before,'Stable metadata')
            self.pins[key]={'path':key,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
            self.cache[key]=json.loads(data)
        if expected:require(self.pins[key]==expected,'Exact root evidence pin')
        return self.cache[key]
    def pin(self,path):self.read(path);return self.pins[str(Path(path).resolve())]

def released_leases(uuids):
    """Momentary seven existing-file probes; release before source/reader work."""
    require(len(uuids)==len(set(uuids))==6,'Six physical UUIDs; GPU6 excluded by AP')
    lab=ROOT/'grpo_workstation_lab/orchestration'
    targets=[(lab/'lease.lock',fcntl.LOCK_SH)]+[(lab/'gpu-leases'/(u+'.lock'),fcntl.LOCK_EX) for u in uuids]
    streams=[]
    try:
        for path,kind in targets:
            stream=path.open('rb');streams.append(stream)
            fcntl.flock(stream.fileno(),kind|fcntl.LOCK_NB)
    finally:
        for stream in reversed(streams):stream.close()
    return {'checked_utc':timestamp(),'nonblocking_existing_file_probes_passed':7,
            'open_mode':'rb','descriptors_retained':0,'lease_files_created_or_written':0,
            'scope':'Availability at probe time only; no GPU ownership reservation or subsequent availability assertion.'}

def write(path,value):
    path=Path(path);require(path.parent==H and path.name.startswith(P+'sustained-helper-v1-'),'New private output namespace')
    body=json.dumps(value,indent=2,allow_nan=False)+'\n';require(len(body.encode())<=COST['report_bytes'],'2MiB helper/report cap')
    with path.open('x') as stream:stream.write(body)

def run_reader(source,review,output,deadline,stem):
    command=[str(ROOT/'benchmarks/.venv/bin/python'),source['path'],'--run','--root-review',str(review),'--output',str(output)]
    stdout=H/(P+'sustained-helper-v1-'+stem+'-stdout.txt');stderr=H/(P+'sustained-helper-v1-'+stem+'-stderr.txt')
    began=time.monotonic();started=timestamp();proc=None
    with stdout.open('xb') as out,stderr.open('xb') as err:
        try:
            proc=subprocess.Popen(command,stdout=out,stderr=err,start_new_session=True)
            code=proc.wait(timeout=max(.01,deadline-time.monotonic()))
        except BaseException:
            if proc is not None and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            raise
    receipt={'command':command,'exit_code':code,'started_utc':started,'finished_utc':timestamp(),
             'wall_seconds':time.monotonic()-began,'stdout':str(stdout),'stderr':str(stderr),
             'GPU_calls':0,'scope':'Owned CPU reader only; no training or queue process'}
    write(H/(P+'sustained-helper-v1-'+stem+'-actual-receipt.json'),receipt)
    require(code==0,'Reader failed; retained logs/receipt, no retry or qualification')
    return receipt

def execute(root,reads,deadline):
    ap_path=H/(P+'admitted-plan-sustained-v3.json');mf_path=H/(P+'queue-manifest-sustained-v3.json')
    require(root['GPU_AP']['path']==str(ap_path) and root['GPU_MF']['path']==str(mf_path),'Canonical sustained AP/MF')
    ap=reads.read(ap_path,root['GPU_AP']);mf=reads.read(mf_path,root['GPU_MF'])
    require(ap['job_label']==mf['label']==LABEL and ap['sustained_runtime']['mode']=='sustained'
      and ap['source_check']['executed_training_source_sha256']==BODY and mf['gpus']==list(range(6))
      and mf['source_sha256']=={**ap['source_sha256'],str(ap_path):root['GPU_AP']['sha256']},'Exact sustained source/all6 schema')
    admission=reads.read(root['GPU_source_admission']['path'],root['GPU_source_admission'])
    require(admission['passed'] and admission['AP']==root['GPU_AP'] and admission['MF']==root['GPU_MF'],'Actual predispatch root admission')
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL;active=job/'worker/candidate'
    receipt=reads.read(job/'receipt.json')
    require(receipt['exit_code']==0 and receipt['label']==LABEL and receipt['reason']=='completed'
      and not receipt.get('timed_out') and not receipt.get('resource_violation')
      and 0<receipt['wall_seconds']<=ap['budget']['queue_seconds'],'Successful bounded C0 required before source/payload closure')
    require(reads.pin(job/'job.json')['sha256']==root['GPU_MF']['sha256'],'Actual MF job alias')
    leases=released_leases(ap['GPU_UUIDs'])
    for ref in PINS.values():require(reads.digest(ref['path'])==ref,'Exact frozen utility sources')
    current={};archived={};hash_begin=time.monotonic();hash_before=reads.bytes
    for name,digest in mf['source_sha256'].items():
        pin=reads.digest(name);require(pin['sha256']==digest,'Current pinned source changed: '+name);current[name]=pin['bytes']
        if digest not in archived:
            pin=reads.digest(job/'sources'/digest);require(pin['sha256']==digest,'Archived source changed: '+digest);archived[digest]=pin['bytes']
    source_hash_bytes=reads.bytes-hash_before
    witnesses=[];updates=[]
    for rank in range(6):
        packed=active/f'packed-retention-rank{rank}.json';mlp=active/f'inner-MLP-checkpoint-bypass-rank{rank}.json'
        runtime=reads.read(packed);m=reads.read(mlp)
        require(runtime['rank']==m['rank']==rank and runtime['completed'] and runtime['maximum_endpoint_updates']==512
           and runtime['executed_SFT_source_sha256']==BODY and runtime['plan_sha256']==root['GPU_AP']['sha256']
           and m['completed'] and not m['primary_failure_retained'] and m['stats']['installed_MLPs']==60
           and m['stats']['MLP_instance_forwards_restored'],'Twelve actual completed rendered-source/MLP witnesses')
        N=runtime['endpoint_updates'];require(type(N) is int and 1<=N<=512,'Real dynamic productiveN')
        updates.append(N);witnesses.extend((reads.pin(packed),reads.pin(mlp)))
    require(len(set(updates))==1,'Shared completed actualN')
    source_output=H/(P+'sustained-helper-v1-source-closure.json')
    closure={'schema':'root_actual_training_source_archive_closure_v1','passed':True,'current_and_archived_sources_closed':True,
      'job_label':LABEL,'AP':root['GPU_AP'],'MF':root['GPU_MF'],'actual_receipt':reads.pin(job/'receipt.json'),
      'source_count':len(current),'unique_archived_sources':len(archived),
      'source_registry_sha256':hashlib.sha256(json.dumps(mf['source_sha256'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
      'executed_training_source_sha256':BODY,'current_source_bytes':sum(current.values()),'archive_bytes':sum(archived.values()),
      'counted_hash_read_bytes':source_hash_bytes,'counted_helper_source_metadata_bytes':reads.bytes,
      'actual_all6_executed_source_witnesses':witnesses,'actual_productive_updates':updates[0],
      'elapsed_seconds':time.monotonic()-hash_begin,'created_utc':timestamp(),'lease_release_probe':leases,
      'GPU_calls':0,'tensor_payload_bytes':0,'qualification':QUAL,'scope':'One fresh current/archive source pass, twelve actual source witnesses; no quality/performance promotion.'}
    write(source_output,closure)
    runtime_review=H/(P+'sustained-helper-v1-runtime-root-review.json');runtime_output=H/(P+'sustained-helper-v1-runtime-result.json')
    write(runtime_review,{'source_review_passed':True,'reader':PINS['runtime'],'cost':RUNTIME_COST,
      'GPU_AP':root['GPU_AP'],'GPU_MF':root['GPU_MF'],'GPU_source_admission':root['GPU_source_admission'],
      'postrun_source_archive_closure':reads.pin(source_output),'lease_provider':PINS['lease'],
      'state_descriptor_provider':PINS['state'],'root_authorization':root['authorization_pin'],
      'created_utc':timestamp(),'decision':'Actual completed600s metadata/counts/clock/energy/cleanup; no promotion.'})
    runtime_receipt=run_reader(PINS['runtime'],runtime_review,runtime_output,deadline,'runtime')
    runtime=reads.read(runtime_output)
    require(runtime['runtime_metadata_closure_passed'] and runtime['mode']=='sustained'
      and runtime['actual_productive_updates']==updates[0] and runtime['measured_loop']['seconds']>=600
      and all(v is False for v in runtime['qualification'].values()),'Actual600s runtime, not short integration or expected values')
    finite_review=H/(P+'sustained-helper-v1-finite-root-review.json');finite_output=H/(P+'sustained-helper-v1-finite-result.json')
    files=[active/'adapters.full.safetensors']+[active/f'rank{i}.training-state.safetensors' for i in range(6)]
    write(finite_review,{'source_review_passed':True,'reader':PINS['finite'],'cost':FINITE_COST,'provider':PINS['finite_provider'],
      'metadata_closure':reads.pin(runtime_output),'actual_productive_updates':updates[0],'job_label':LABEL,
      'files':[str(p) for p in files],'root_authorization':root['authorization_pin'],'created_utc':timestamp(),
      'decision':'One351104240B complete terminal/six-state finite/AdamN/ordered-shard pass; no promotion.'})
    finite_receipt=run_reader(PINS['finite'],finite_review,finite_output,deadline,'finite')
    finite=reads.read(finite_output)
    require(finite['tensor_integrity_passed'] and finite['single_full_payload_pass'] and finite['logical_payload_bytes']==351104240
      and finite['actual_productive_updates']==updates[0] and finite['metadata_closure']==reads.pin(runtime_output)
      and all(v is False for v in finite['qualification'].values()),'Actual finiteN closure; no replacement of held quality')
    phase_reads={'helper_source_archive_and_metadata':reads.bytes,'runtime_source_metadata':runtime['metadata_source_bytes'],
      'finite_source_metadata':finite['logical_source_metadata_bytes'],'finite_saved_state_payload':finite['logical_payload_bytes']}
    return {'schema':'sft31_actual_sustained_postrun_pipeline_closure_v1','passed':True,'job_label':LABEL,
      'actual_productive_updates':updates[0],'measured_loop':runtime['measured_loop'],'source_archive_closure':reads.pin(source_output),
      'runtime':reads.pin(runtime_output),'finite':reads.pin(finite_output),'actual_reader_receipts':[runtime_receipt,finite_receipt],
      'lease_release_probe':leases,'phase_logical_read_bytes':phase_reads,'summed_logical_read_bytes':sum(phase_reads.values()),
      'physical_disk_read_bytes':None,'GPU_calls':0,'training_updates':0,'qualification':QUAL,
      'scope':'Actual600s interval/source/count/finite state closure only. Root decides numerical/pilot/performance/sustained-target/broader qualification separately.'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--root-review',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"job_reads":0,"source_hashes":0,"tensor_payload_reads":0,"GPU_calls":0}');return
    require(args.root_review and os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
      and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'Root-authorized CPU46/math1/CVD empty only')
    resource.setrlimit(resource.RLIMIT_AS,(COST['RAM_bytes'],)*2);resource.setrlimit(resource.RLIMIT_FSIZE,(COST['report_bytes'],)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole postrun pipeline90s')))
    signal.alarm(90);began=time.monotonic();reads=Reads();root=reads.read(args.root_review)
    require(root['root_authorized'] and root['source_review_passed'] and root['cost']==COST
      and reads.digest(__file__)==root['helper'],'Exact root authority/source/cost before any job read')
    root['authorization_pin']=reads.pin(args.root_review)
    value=execute(root,reads,began+90);value.update(created_utc=timestamp(),wall_seconds=time.monotonic()-began,cost=COST)
    output=H/(P+'sustained-helper-v1-closed-readout.json');write(output,value);signal.alarm(0)
    print(json.dumps({'passed':True,'actual_productive_updates':value['actual_productive_updates'],
      'seconds':value['measured_loop']['seconds'],'useful_MFU_pct':value['measured_loop']['estimated_mfu_pct_of_nominal_dense_bf16'],
      'logical_read_bytes':value['summed_logical_read_bytes'],'wall_seconds':value['wall_seconds'],'output':str(output)}))

if __name__=='__main__':main()
