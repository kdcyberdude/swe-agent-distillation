"""Recover earned preclip gradients after the retained publication failure; CPU only."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import struct
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
PREFIX='baseline32k-small-SFT-checkpoint-ablation-'
PREP=HERE/(PREFIX+'recovery-PREP-v1.json');OUT=HERE/(PREFIX+'recovery-readout-v1.json')
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-SFT-checkpoint-earlystop-ablation-v1'
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def stat(path):
    value=Path(path).stat();return [value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns]
def ref(path):return dict(path=str(path),sha256=sha(path))
def require(value,message):
    if not value:raise ValueError(message)
def write(path,value):
    with Path(path).open('x') as file:json.dump(value,file,indent=2,allow_nan=False);file.write('\n')
def header(path):
    with Path(path).open('rb') as file:
        size=struct.unpack('<Q',file.read(8))[0];require(0<size<65536,'Bounded original gradient header')
        data=file.read(size);return json.loads(data),8+size,hashlib.sha256(data).hexdigest()

def prepare():
    frozen=read(HERE/(PREFIX+'PREP-v1.json'));receipt=read(JOB/'receipt.json');summary=read(JOB/'worker/summary.json')
    require(receipt['exit_code']==1 and receipt['reason']=='completed' and not receipt['timed_out']
        and summary['exit_code']==1 and summary['completed_ranks']==6,'Actual naturally closed failed publication')
    inputs=[]
    for rank in range(6):
        failure=JOB/'worker'/f'rank{rank}.baseline-failure.json';error=read(failure)
        require(error['type']=='FileExistsError' and str(JOB/'worker'/f'rank{rank}.json') in error['message'],
            'Actual original warmup-rank publication collision')
        path=JOB/'worker'/f'rank{rank}.gradients.safetensors';data,offset,digest=header(path)
        require(set(data)=={f'parameter_{i}' for i in range(100)} and all(row['dtype']=='BF16' for row in data.values()),
            'Actual100 represented BF16 reduced/preclip gradient exports')
        provenance=JOB/'worker'/f'rank{rank}.checkpoint-provenance.json';trace=read(provenance)
        require(trace['repetition']==1 and len(trace['rows'])==560 and trace['overflow'] is False
            and trace['restoration_errors']==[],'Actual warmup and measured replay provenance/restoration')
        inputs.append(dict(rank=rank,path=str(path),stat=stat(path),header=data,offset=offset,
            header_sha256=digest,failure=ref(failure),provenance=ref(provenance)))
    sources={str(Path(__file__).resolve()):sha(Path(__file__).resolve())}
    for name in ('observer','worker','controller'):
        path=HERE/(PREFIX+name+'-v1.py');require(sha(path)==frozen['source_sha256'][str(path)],'Frozen running implementation retained')
        sources[str(path)]=sha(path)
    metric=HERE/'baseline32k-large-SFT-fusedKV-pilot-controller-v1.py'
    sources[str(metric)]=sha(metric)
    return dict(default_off=True,dispatch_allowed=False,receipt=ref(JOB/'receipt.json'),summary=ref(JOB/'worker/summary.json'),
        frozen_PREP=ref(HERE/(PREFIX+'PREP-v1.json')),source_sha256=sources,inputs=inputs,
        controls=frozen['gradient_controls'],policy=frozen['comparison_policy'],metrics_source=str(metric),
        scope='Only earned rep1 raw-gradient exports after original all100 finite/digest checks; original FileExistsError and zero measured Adam retained. No reconstructed missing current loss/norm/time.',
        CPU=43,max_seconds=60,max_RAM_bytes=2**30,framework_imports=0,GPU_calls=0)

def recover():
    import numpy as np
    began=time.monotonic();plan=read(PREP)
    require(plan['default_off'] is True and plan['dispatch_allowed'] is False
        and all(sha(path)==digest for path,digest in plan['source_sha256'].items()),'Frozen recovery source plan only')
    source=Path(plan['metrics_source']).read_text();tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('accept','summarize')]
    scope=dict(POLICY=plan['policy'],math=math,statistics=statistics)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'original-declared-scalar-policy','exec'),scope)
    def load(path,expected_stat):
        require(stat(path)==expected_stat,'Original earned gradient file stable before read')
        rows,offset,_=header(path);digest=hashlib.sha256();values={}
        with Path(path).open('rb') as file:
            for i in range(100):
                row=rows[f'parameter_{i}'];require(row['dtype']=='BF16','Same represented gradient dtype')
                start,end=row['data_offsets'];file.seek(offset+start);data=file.read(end-start)
                require(len(data)==end-start==math.prod(row['shape'])*2,'Exact original tensor byte range')
                digest.update(data)
                values[f'parameter_{i}']=np.frombuffer(data,dtype='<u2').astype(np.uint32).__lshift__(16).view(np.float32)
        require(stat(path)==expected_stat,'Original gradient file stable after read')
        return values,rows,digest.hexdigest()
    controls={}
    for name,record in plan['controls'].items():
        values,rows,digest=load(record['path'],record['stat'])
        require(digest==record['gradient_sha256'],'Actual paid reference tensor bytes join original ordered digest')
        controls[name]=(values,rows,digest)
    reports=[]
    for item in plan['inputs']:
        require(time.monotonic()-began<60,'Bounded CPU-only actual recovery')
        values,rows,digest=load(item['path'],item['stat']);finite=all(bool(np.isfinite(value).all()) for value in values.values())
        require(finite and len(values)==100,'All100 actual earned gradients finite')
        norm_squared=sum(float(np.dot(value.astype(np.float64),value.astype(np.float64))) for value in values.values())
        comparisons={}
        for name,(control,control_rows,_) in controls.items():
            metrics=[]
            for i in range(100):
                key=f'parameter_{i}';require(rows[key]['shape']==control_rows[key]['shape'],'Exact represented parameter geometry')
                a,b=values[key].astype(np.float64),control[key].astype(np.float64);delta=a-b
                metric=scope['accept']('raw_gradient',bool(np.isfinite(a).all() and np.isfinite(b).all()),
                    float(np.dot(b,b)),float(np.dot(delta,delta)),float(np.abs(b).max()),float(np.abs(delta).max()))
                metric['key']=key;metrics.append(metric)
            comparisons[name]=scope['summarize'](metrics)
        trace=read(item['provenance']['path']);exits={};readers=[]
        for rep in (0,1):
            counts={}
            for row in trace['rows']:
                if row['repetition']==rep and row['event']=='checkpoint_exit':
                    label=row['phase']+':'+str(row['error']);counts[label]=counts.get(label,0)+1
            exits[str(rep)]=counts
            entries=[row for row in trace['rows'] if row['repetition']==rep and row['event']=='attention_entry' and row['is_reader']]
            changed=[]
            for layer in sorted({row['layer'] for row in entries}):
                pair=[row for row in entries if row['layer']==layer];require(len(pair)==2,'Actual original/recompute reader entries')
                identity=lambda row:{name:[t['identity'] for t in data['tensors']] for name,data in row['shared']['entries'].items()}
                if identity(pair[0])!=identity(pair[1]):changed.append(layer)
            readers.append(dict(repetition=rep,reader_layers=len({row['layer'] for row in entries}),changed_identity_layers=changed))
        reports.append(dict(rank=item['rank'],ordered_raw_gradient_sha256=digest,finite_gradients=100,
            CPU_derived_raw_gradient_norm=math.sqrt(norm_squared),CPU_derived_norm_is_not_observed_publication=True,
            comparisons=comparisons,checkpoint_exits=exits,shared_reader_identity_checks=readers,
            provenance_ref=item['provenance'],provenance_complete=True,restore_errors=[]))
    require(len({row['ordered_raw_gradient_sha256'] for row in reports})==1,'All6 actual reduced preclip exports have identical bytes')
    return dict(schema='actual_checkpoint_ablation_publication_failure_recovery_v1',source=ref(Path(__file__).resolve()),
        recovery_PREP=ref(PREP),original_receipt=plan['receipt'],actual_outer_exit_code=1,
        original_failure='FileExistsError publishing measured row to original warmup rank*.json; retained unchanged.',
        measured_Adam_steps=0,source_backed_postbackward_preclip_export=True,raw_gradient_qualification=False,
        missing_observed_measured_loss=None,missing_observed_measured_gradient_norm=None,missing_observed_measured_time=None,
        per_rank=reports,original_declared_policy=plan['policy'],policy_unchanged=True,
        CPU_seconds=time.monotonic()-began,framework_imports=0,GPU_calls=0,model_or_state_payload_reads=0,
        gradient_payload_bytes_read=sum(item['stat'][2] for item in plan['inputs'])+sum(item['stat'][2] for item in plan['controls'].values()),
        interpretation='Observed replay entries and original/exported tensor bytes are evidence; identical Tensor identities are not value equality. Retained publication failure is not a gradient-policy rejection. No GPU rerun needed for recovered comparisons.',
        numerical_qualified=False,quality_qualified=False,performance_qualified=False,useful_MFU=None)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');parser.add_argument('--read-closed',action='store_true')
    args=parser.parse_args()
    if args.prepare or args.read_closed:
        require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU43/no CUDA visibility')
        resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(60)
        if args.prepare:write(PREP,prepare());print(json.dumps(dict(PREP_sha256=sha(PREP))))
        else:
            value=recover();write(OUT,value);print(json.dumps(dict(readout_sha256=sha(OUT),CPU_seconds=value['CPU_seconds'],
                actual_exit=1,comparisons=value['per_rank'][0]['comparisons'])))
    else:print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"payload_reads":0}')
