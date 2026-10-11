"""Root in-turn authorized retained JSON only; zero tensor/header/library reads."""
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-numerical-pair-readout-prep-resume-20261011-'
JOB_ROOT=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs')
MAX=32*2**20
SINGLE=2*2**20

def require(ok,msg):
    if not ok:raise ValueError(msg)

def main():
    require(os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Authorized CPU44 metadata-only')
    require(all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'Math1')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s metadata cap')));signal.alarm(120)
    sys.dont_write_bytecode=True;sys.pycache_prefix='/tmp/sft_pair_actual_metadata_20261011'
    started=time.monotonic();total=0;cache={};refs=[]
    allowed=set()
    for arm in ('control','candidate'):
        label=f'sft31_placement_replay_numerical_capture_{arm}_endpoint_recovery_resume_20261011_v1';job=JOB_ROOT/label
        allowed.update(str(job/p) for p in ['job.json','launch.json','receipt.json','worker/executed-plan.json','worker/candidate/result.json'])
        allowed.update(str(job/f'worker/candidate/rank{r}{suffix}.json') for r in range(6) for suffix in ('','.pre-reduction'))
        allowed.add(str(HERE/f'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-admitted-{arm}-v1.json'))
    source_paths={str(HERE/(PREFIX+'reader-v1.py')),str(HERE/(PREFIX+'preparation-v1.json')),str(HERE/'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-preparation-v1.json'),str(HERE.parent/'gpu_queue.py')}
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            name=os.fsdecode(args[0]);mode=args[1]
            if isinstance(mode,str) and any(k in mode for k in ('w','a','x','+')):
                require(name in {str(HERE/(PREFIX+'actual-metadata-alignment-v1.json')),str(HERE/(PREFIX+'actual-metadata-failure-v2.json'))},'Only owned receipt writes')
            elif name.startswith('/home/kd/Desktop/proj/gemma_swe/'):
                require(name in allowed|source_paths,'Only explicitly authorized JSON/source paths; no payload/library/artifact bytes')
    sys.addaudithook(audit)
    def read(path):
        nonlocal total
        path=Path(path);require(str(path) in allowed|source_paths,'Declared metadata/source');require(path.resolve()==path and not path.is_symlink(),'Canonical metadata path')
        if str(path) in cache:return cache[str(path)]
        st=path.stat();require(st.st_size<=SINGLE and total+st.st_size<=MAX,'Metadata stat cap before read');raw=path.read_bytes();total+=len(raw)
        after=path.stat();require((st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns),'Stable retained metadata')
        ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());refs.append(ref)
        value=json.loads(raw) if path.suffix=='.json' else raw;cache[str(path)]=(value,ref);return value,ref
    # Compile exact reader source, no source-loader/bytecode or framework imports.
    raw,reader_ref=read(HERE/(PREFIX+'reader-v1.py'));scope={'__file__':reader_ref['path'],'__name__':'actual_metadata_only_reader'};exec(compile(raw,reader_ref['path'],'exec'),scope)
    prep,prep_ref=read(HERE/(PREFIX+'preparation-v1.json'));endpoint,endpoint_ref=read(HERE/'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-preparation-v1.json');queue_raw,queue_ref=read(HERE.parent/'gpu_queue.py')
    require(b'active["leases"].close()' in queue_raw and queue_raw.index(b'active["leases"].close()')<queue_raw.index(b'"receipt.json", receipt'),'Pinned original queue closes owned leases before receipt publication')
    records={};actives={};summaries={};plans={};results={}
    try:
        for arm in ('control','candidate'):
            label=prep['jobs'][arm];job=JOB_ROOT/label;active=job/'worker/candidate';actives[arm]=str(active)
            receipt,receipt_ref=read(job/'receipt.json');require(receipt['label']==label and receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out'] and 'resource_violation' not in receipt,'Successful exact C0 before any arm worker metadata')
            mf,mf_ref=read(job/'job.json');launch,launch_ref=read(job/'launch.json')
            command=[arg.replace('{output}',str(job/'worker')) for arg in mf['command']]
            require(mf['label']==label and mf['gpus']==receipt['gpus']==launch['gpus']==list(range(6)) and mf['environment']=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'} and mf['diagnostic_timing'] is True and receipt['command']==launch['command']==command and launch['job_sha256']==mf_ref['sha256'] and launch['source_sha256']==mf['source_sha256'] and launch['uuids']==prep['contract']['GPU_UUIDs'],'Exact manifest/actual resolved launcher/receipt/source/UUID joins')
            require(command[2:4]==['--run','--plan'],'Actual controller argv')
            ap_path=Path(command[4]);ap,ap_ref=read(ap_path);executed,executed_ref=read(job/'worker/executed-plan.json');plans[arm]=ap
            require(ap==executed and mf['source_sha256'][str(ap_path)]==ap_ref['sha256'] and ap['job_label']==label and ap['schema']=='sft31_root_admitted_numerical_capture_v1' and ap['numerical_capture']['contract']==prep['capture_contract'] and all(ap[k]==v for k,v in prep['common_AP_fields'].items()),'Actual issued/executed AP and original checkpoint/corpus/initializer/objective/Adam/source')
            require(ap['source_sha256']=={k:v for k,v in mf['source_sha256'].items() if k!=str(ap_path)},'Exact AP to queue source map; counts distinct logical source paths')
            result,result_ref=read(active/'result.json');results[arm]=result
            require(result['world_size']==6 and result['uuids']==prep['contract']['GPU_UUIDs'] and result['inputs_sha256']==prep['contract']['original_corpus']['sha256'] and result['checkpoint_header_sha256']==prep['contract']['checkpoint_identity']['header_sha256'] and result['checkpoint_bytes']==prep['contract']['checkpoint_identity']['bytes'] and result['lora_rank']==32 and result['lora_alpha']==64 and result['numerical_capture_only'] is True and result['capture_timing_excluded_from_performance'] is True and result['performance_qualified'] is False and result['numerical_qualified'] is False and result['measured_loop']['profiling_diagnostic'] is True and result['measured_loop']['throughput_comparable'] is False,'Source/current checkpoint original LoRA/request and capture timing/qualification scope')
            records[arm]=[];initial=[];groups=[];tensorbytes=[];payloadrefs=[]
            for rank in range(6):
                record,record_ref=read(active/f'rank{rank}.pre-reduction.json');rows,row_ref=read(active/f'rank{rank}.json');per_rank=result['per_rank'][rank]
                late={'root_complete_seconds','root_complete_nanoseconds'}
                require(rows['rows'][0]==per_rank['rows'][0] and late.isdisjoint(rows['rows'][1]) and late<=set(per_rank['rows'][1]) and rows['rows'][1]=={k:v for k,v in per_rank['rows'][1].items() if k not in late},'Rank file precedes native completion: exact two source-proven late stop-clock fields only')
                require(rows['rank']==per_rank['rank']==rank and len(rows['rows'])==2 and [r['repetition'] for r in rows['rows']]==[0,1] and [r['optimizer_step'] for r in rows['rows']]==[1,1] and all(r['batch_index']==0 and r['batch_sha256']==record['marker'][2] and r['global_target_tokens']==417 and r['global_input_tokens']==9581 and r['profiled'] is False for r in rows['rows']),'Actual discarded warm then one genuine Adam1/original batch/normalization and scalar row joins')
                require(per_rank['sustained']['updates']==1 and per_rank['sustained']['controls']==2 and per_rank['parameter_names']==record['parameter_names'] and per_rank['initial_adapter_sha256']==record['marker'][3],'Actual runtime/counts/named model/initial shard capture join')
                scope['check_record'](record,arm,rank,prep['contract'],str(active));records[arm].append(record);initial.append(record['marker'][3]);groups.append(len(record['groups']));tensorbytes.append(record['captured_tensor_bytes']);payloadrefs.append(record['payload'])
            summaries[arm]=dict(C0=receipt_ref,MF=mf_ref,launch=launch_ref,AP=ap_ref,executed_AP=executed_ref,result=result_ref,source_count=len(ap['source_sha256']),manifest_source_count=len(mf['source_sha256']),wall_seconds=receipt['wall_seconds'],payload_refs=payloadrefs,producer_payload_bytes=sum(p['bytes'] for p in payloadrefs),captured_tensor_bytes_per_rank=tensorbytes,group_counts_per_rank=groups,initial_physical_rank_shard_SHA256=initial)
        for k in ('checkpoint_identity','original_corpus','earned_initializer_state_proof','GPU_UUIDs','budget','sustained_runtime'):
            require(plans['control'][k]==plans['candidate'][k],'Common pair '+k)
        alignment=scope['align'](records,prep['contract'],actives)
        require(all(summaries[a]['producer_payload_bytes']<=2**30 for a in summaries),'Each original bounded artifact envelope')
        alignment.update(schema='sft31_actual_pair_gradient_metadata_alignment_v1',created_utc=datetime.now(timezone.utc).isoformat(),actual_metadata_alignment_passed=True,reader=reader_ref,preparation=prep_ref,endpoint_preparation=endpoint_ref,queue_source=queue_ref,arms=summaries,metadata_evidence=refs,metadata_bytes_read=total,elapsed_seconds=time.monotonic()-started,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,actual_source_archives_read=False,actual_tensor_bytes_read=0,independent_payload_stat_or_SHA=False,lease_scope='C0 source-bound queue finish closes owned leases before receipt; root reported full-six released at23:58:46. No live ownership sensing/read in this task.',runtime_scope='Exact issued/executed AP, warm+Adam1/result/capture descriptors checked; no new whole-source/archive or terminal finite scan',witnessed_native_reduction=dict(incoming_dtype='torch.bfloat16',reduce_dtype='torch.bfloat16',orig_dtype='torch.bfloat16',op='RedOpType.AVG',rank_order=list(range(6)),predivide_factor=None,postdivide_factor=None,gradient_divide_factor=None,force_sum=False,backend='nccl',torch='2.13.0+cu130',CUDA_build='13.0',NCCL=[2,29,7],tree_and_accumulation_arithmetic_unknown=True))
        with (HERE/(PREFIX+'actual-metadata-alignment-v1.json')).open('x') as handle:json.dump(alignment,handle,indent=2,allow_nan=False);handle.write('\n')
        print(json.dumps({'passed':True,'paired_gradients':alignment['paired_gradient_count'],'groups_per_rank':summaries['control']['group_counts_per_rank'],'payload_bytes_per_arm':{a:summaries[a]['producer_payload_bytes'] for a in summaries},'metadata_bytes_read':total,'seconds':alignment['elapsed_seconds'],'array_bytes_read':0,'qualification':alignment['qualification']}))
    except BaseException as error:
        with (HERE/(PREFIX+'actual-metadata-failure-v2.json')).open('x') as handle:json.dump(dict(type=type(error).__name__,message=str(error),metadata_bytes_read=total,tensor_bytes_read=0),handle,indent=2)
        raise
    finally:signal.alarm(0)
if __name__=='__main__':main()
