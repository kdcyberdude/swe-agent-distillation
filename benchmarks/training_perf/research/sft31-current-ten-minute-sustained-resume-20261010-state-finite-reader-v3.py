"""Default-off one fresh terminal/six-state stream, expected real AdamN; no training."""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types
H=Path(__file__).resolve().parent;P='sft31-current-ten-minute-sustained-resume-20261010-'
PROVIDER=H/'sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py'
COST={'CPU':46,'math_threads':1,'RAM_bytes':4*2**30,'wall_seconds':90,'metadata_source_bytes':128*2**20,
      'payload_hard_bytes':351104240,'stream_chunk_bytes':2**20,'report_bytes':2*2**20,'GPU_calls':0}
QUAL=dict.fromkeys(('numerical','pilot','performance','broader_quality','sustained_MFU','time_to_equivalent_quality','hardware_limit'),False)
class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('torch','triton','numpy','cupy','transformers','safetensors'):
            raise RuntimeError('Framework forbidden during saved-state integrity')

def require(ok,message):
    if not ok:raise ValueError(message)

def provider(source,N):
    base=types.ModuleType('unchanged_private_stream_provider');base.__file__=str(PROVIDER)
    exec(compile(source,str(PROVIDER),'exec'),base.__dict__)
    tree=ast.parse(source);definitions={n.name:ast.get_source_segment(source,n) for n in tree.body if isinstance(n,ast.FunctionDef)}
    scope={**base.__dict__,'expected_step':N}
    before='actual["scalar"] == 6';after='actual["scalar"] == expected_step'
    validate=definitions['validate_state'];require(validate.count(before)==1,'One exact actualAdamN scalar seam')
    exec(compile(validate.replace(before,after,1),str(Path(__file__))+':expected_AdamN_only','exec'),scope)
    before='                nonfinite += sum((value & mask) == mask for value in words)'
    after=before+'\n                if name.endswith("_exp_avg_sq"):\n                    sign = 1 << (8 * width - 1)\n                    require(all(not (word & sign) or (word & (sign - 1)) == 0 for word in words), "Nonnegative second moments: " + name)'
    stream=definitions['stream_file'];require(stream.count(before)==1,'Exact retained nonnegative IEEE moment seam')
    exec(compile(stream.replace(before,after,1),str(Path(__file__))+':unchanged_moment_integrity_seam','exec'),scope)
    return base,scope['stream_file'],scope['validate_state']

def integration_prerequisite(runtime_ref,finite_ref):
    """Root calls only after genuine successful runtime and the admitted single pass."""
    def read(ref):
        p=Path(ref['path']);data=p.read_bytes();require(len(data)==ref['bytes'] and hashlib.sha256(data).hexdigest()==ref['sha256'],'Exact closed evidence pin');return json.loads(data)
    runtime,finite=read(runtime_ref),read(finite_ref)
    require(runtime['runtime_metadata_closure_passed'] and runtime['mode']=='integration' and runtime['actual_productive_updates']==6
      and runtime['actual_original_batch_indices']==list(range(6)) and runtime['source_runtime_counts_and_cleanup_passed']
      and finite['tensor_integrity_passed'] and finite['actual_productive_updates']==6 and finite['metadata_closure']==runtime_ref
      and finite['job_label']==runtime['job_label'] and finite['single_full_payload_pass']
      and finite['all1320_Adam_step_scalars_exactlyN'] and finite['all_Adam_second_moments_nonnegative']
      and finite['terminal_matches_ordered_six_local_parameter_shards']
      and all(v is False for v in runtime['qualification'].values()) and all(v is False for v in finite['qualification'].values()),
      'Actual C0 allbatch6 source/count/fit/finite closes; no failed-C0 promotion')
    return {'schema':'root_actual_sustained_integration_prerequisite_v2','passed':True,'job_label':runtime['job_label'],
      'actual_productive_updates':6,'actual_original_batch_indices':list(range(6)),
      'source_runtime_counts_and_cleanup_passed':True,'finite_state_and_terminal_passed':True,
      'executed_training_source_sha256':runtime['executed_training_source_sha256'],
      'runtime':runtime_ref,'finite':finite_ref,'qualification':QUAL,
      'scope':'Admits600s successor only; no numerical/pilot/controlled-speed/sustained-MFU promotion.'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--root-review',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"tensor_payload_bytes":0,"GPU_calls":0}');return
    require(args.root_review and args.output and not args.output.exists(),'Root-bound append-only finite scan')
    require(os.sched_getaffinity(0)=={COST['CPU']} and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')),'CPU1/math1 emptyCVD')
    sys.meta_path.insert(0,NoFramework());resource.setrlimit(resource.RLIMIT_AS,(COST['RAM_bytes'],COST['RAM_bytes']))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Finite90s')));signal.alarm(90);began=time.monotonic()
    require(args.root_review.stat().st_size<=4*2**20,'Bounded root review before read')
    review=json.loads(args.root_review.read_text())
    require(review['source_review_passed'] and review['cost']==COST and hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==review['reader']['sha256'],'Exact root cost/source before payload')
    source=PROVIDER.read_text();require(hashlib.sha256(source.encode()).hexdigest()==review['provider']['sha256'],'Immutable finite scanner provider')
    base,stream,validate=provider(source,review['actual_productive_updates']);budget=base.Budget(source=COST['metadata_source_bytes'],payload=COST['payload_hard_bytes'])
    budget.count(len(source.encode())+Path(__file__).stat().st_size+args.root_review.stat().st_size)
    closure,pin=base.pin_json(review['metadata_closure']['path'],budget)
    require(pin==review['metadata_closure'] and closure['runtime_metadata_closure_passed'] and closure['actual_productive_updates']==review['actual_productive_updates']
      and closure['job_label']==review['job_label'] and 1<=closure['actual_productive_updates']<=512,'Actual successful runtime before tensor values')
    active=H.parents[1]/'results/training_perf/gpu_queue/jobs'/closure['job_label']/'worker/candidate'
    files=[active/'adapters.full.safetensors']+[active/f'rank{i}.training-state.safetensors' for i in range(6)]
    require([str(p) for p in files]==review['files'] and sum(p.stat().st_size for p in files)==COST['payload_hard_bytes'],'Exactly needed terminal and six complete states351104240B')
    terminal=stream(files[0],budget);geometry={name:v['shape'] for name,v in terminal['tensors'].items()}
    require(terminal['tensor_count']==220 and all(v['dtype']=='BF16' for v in terminal['tensors'].values()),'All220 complete BF16 terminal parameters')
    joined={name:hashlib.sha256() for name in geometry};names=None;records=[];metadata_pins=[]
    for rank,path in enumerate(files[1:]):
        metadata,pin=base.pin_json(path.with_suffix('.json'),budget);metadata_pins.append(pin)
        if names is None:names=metadata['parameter_names']
        require(metadata['parameter_names']==names and set(names)==set(geometry),'Same full220 parameter namespace all6')
        record=stream(path,budget,{f'parameter_{i}':joined[name] for i,name in enumerate(names)})
        validate(record,metadata,names,geometry,rank);records.append(record)
    require(budget.payload_bytes==COST['payload_hard_bytes'] and all(joined[name].hexdigest()==terminal['tensors'][name]['represented_sha256'] for name in names),'One pass and complete terminal matches ordered six local shards')
    result={'schema':'sft31_actual_continuous_single_pass_state_integrity_v3','tensor_integrity_passed':True,'actual_productive_updates':closure['actual_productive_updates'],
      'job_label':closure['job_label'],'metadata_closure':review['metadata_closure'],'fresh_terminal':terminal,'fresh_rank_states':records,
      'all1320_Adam_step_scalars_exactlyN':True,'all_Adam_second_moments_nonnegative':True,'terminal_matches_ordered_six_local_parameter_shards':True,
      'single_full_payload_pass':True,'logical_payload_bytes':budget.payload_bytes,'logical_source_metadata_bytes':budget.source_bytes,
      'metadata_pins':metadata_pins,'cost':COST,'created_utc':datetime.now(timezone.utc).isoformat(),'CPU_seconds':time.monotonic()-began,
      'GPU_calls':0,'training_updates':0,'framework_imports':0,'qualification':QUAL,'scope':'Fresh finite/AdamN/terminal-shard correspondence only; no new training/NLL/reference/trace reads or automatic promotion.'}
    body=json.dumps(result,separators=(',',':'),allow_nan=False)+'\n';require(len(body.encode())<=COST['report_bytes'],'Finite report2MiB')
    with args.output.open('x') as out:out.write(body)
    signal.alarm(0);print(json.dumps({k:result[k] for k in ('tensor_integrity_passed','actual_productive_updates','CPU_seconds','logical_payload_bytes')}))

if __name__=='__main__':main()
