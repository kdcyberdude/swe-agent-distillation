"""Focused source/scalar proof; actual completed metadata, synthetic tiny bytes only."""
import ast
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import tempfile
import time

H=Path(__file__).resolve().parent
P='sft31-current-ten-minute-sustained-resume-20261010-'
ROOT=H.parents[2]
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_current_ten_minute_integration_resume_20261010_v3'
checks=[];logical_bytes=0;pins={}

def require(ok,message):
    if not ok:raise ValueError(message)

def read(path):
    global logical_bytes
    path=Path(path);data=path.read_bytes();logical_bytes+=len(data)
    require(logical_bytes<=32*2**20,'32MiB proof metadata/source ceiling')
    pins[str(path)]={'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    return data

def load(suffix,name):
    path=H/(P+suffix);source=read(path).decode();ast.parse(source)
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    exec(compile(source,str(path),'exec'),module.__dict__)
    return module

def check(name,call):call();checks.append(name)

def rejects(call):
    try:call()
    except (ValueError,KeyError):return
    raise AssertionError('Actual predicate did not reject invalid scalar fixture')

def pin(path):
    data=Path(path).read_bytes();return {'path':str(path),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}

def main():
    started=time.monotonic()
    require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU46 empty CUDA only')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,)*2)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('90s proof')));signal.alarm(90)
    m=load('runtime-reader-v3.py','private_metadata_reader');f=load('state-finite-reader-v3.py','private_finite_reader')
    for module in (m,f):
        old=sys.argv;sys.argv=[module.__file__]
        try:
            out=io.StringIO()
            with contextlib.redirect_stdout(out):module.main()
            require(json.loads(out.getvalue())['default_off'],'Actual CLI default off')
        finally:sys.argv=old
    checks.append('both actual default-off main paths')
    actual=json.loads(read(JOB/'worker/candidate/result.json'))
    prep=json.loads(read(H/(P+'preparation-integration-v3.json')))
    raw=json.loads(read(JOB/'worker/candidate/raw-resident-route-rank0.json'))
    mlp=json.loads(read(JOB/'worker/candidate/inner-MLP-checkpoint-bypass-rank0.json'))
    check('actual completed N6 layer scalar schema/counts',lambda:m.layer(raw,6))
    check('actual completed N6 original trajectory scalar schema',lambda:m.trajectory(actual['per_rank'][0],prep,6))
    check('actual completed sixty-method MLP receipt schema',lambda:m.mlp(mlp,0,6))
    check('actual wrong productiveN rejects',lambda:rejects(lambda:m.layer(raw,5)))
    altered=copy.deepcopy(raw);altered['stats']['layer_protocol']['cleanup_errors']=['synthetic cleanup']
    check('actual cleanup error rejects',lambda:rejects(lambda:m.layer(altered,6)))
    altered=copy.deepcopy(actual['per_rank'][0]);altered['rows'][2]['optimizer_step']=1
    check('actual discontinuous Adam rejects',lambda:rejects(lambda:m.trajectory(altered,prep,6)))
    e=m.counts(15);larger=copy.deepcopy(raw);s=larger['stats'];p=s['layer_protocol']
    larger['actual_training_updates']=15;p['phases']=[[n,k] for n in range(16) for k in ('forward','backward')]
    p['layer_forward_recompute_calls']=s['owner_layer_visits']=e['outer'];p['private_VJP_calls']=e['VJP']
    s['raw_gathers_started']=s['raw_gathers_returned']=e['gathers'];s['owner_eviction_stream_sync_calls']=e['gathers']-1
    p['new_device_synchronizations_started']=p['new_device_synchronizations_returned']=2*e['gathers']
    check('synthetic N15 actual layer validator is parameterized',lambda:m.layer(larger,15))
    for path,name in ((m.LEASE,'validate_witness'),(m.STATE,'state_descriptors')):
        source=read(path).decode();node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
        ns={'ROOT':ROOT,'require':m.require,'pathlib':__import__('pathlib'),'JOB':JOB,'MF_SHA':'synthetic'}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path)+':real_signature','exec'),ns)
        require(callable(ns[name]),'Real retained helper compiles')
    checks.append('exact retained helper definitions and real signatures')
    source=read(f.PROVIDER).decode();base,stream,validate=f.provider(source,15)
    require(validate.__globals__['expected_step']==15,'Actual expectedN binding')
    check('real expectedN provider preserves original Budget and stream globals',lambda:require(stream.__globals__['FORMATS']==base.FORMATS,'Same IEEE contract'))
    with tempfile.TemporaryDirectory(prefix='sft31-sustained-reader-proof-') as directory:
        directory=Path(directory)
        def tensor_file(name,dtype,shape,payload):
            path=directory/(name+'.safetensors');header=json.dumps({name:{'dtype':dtype,'shape':shape,'data_offsets':[0,len(payload)]}},separators=(',',':')).encode()
            path.write_bytes(struct.pack('<Q',len(header))+header+payload);return path
        path=tensor_file('optimizer_0_step','F32',[],struct.pack('<f',15))
        record=stream(path,base.Budget(payload=4096))
        require(record['tensors']['optimizer_0_step']['scalar']==15 and record['single_full_file_pass'],'Tiny actual F32 scalar read')
        checks.append('real stream tiny F32 AdamN scalar and complete extents')
        check('real stream positive F64 scalar',lambda:require(stream(tensor_file('scalar','F64',[],struct.pack('<d',15)),base.Budget(payload=4096))['tensors']['scalar']['scalar']==15,'F64 scalar'))
        check('real stream BF16 finite bits',lambda:stream(tensor_file('parameter_0','BF16',[1],struct.pack('<H',0x3f80)),base.Budget(payload=4096)))
        check('real stream nonfinite rejects',lambda:rejects(lambda:stream(tensor_file('bad','F32',[1],struct.pack('<I',0x7f800000)),base.Budget(payload=4096))))
        check('real stream negative second moment rejects',lambda:rejects(lambda:stream(tensor_file('optimizer_0_exp_avg_sq','BF16',[1],struct.pack('<H',0xbf80)),base.Budget(payload=4096))))
        names=['lora_'+str(i) for i in range(220)];geometry={name:[6,1] for name in names}
        metadata={'format':'sft_local_adapter_adam_state_v1','rank':0,'world_size':6,'parameter_names':names,'full_adapter_file':'adapters.full.safetensors','tensors':{}}
        record={'tensors':{}}
        for i,name in enumerate(names):
            common={'parameter_name':name,'global_shape':[6,1],'local_shape':[1,1],'distributed':True,'mesh_ranks':list(range(6)),'mesh_coordinate':[0],'placements':['S(0)'],'dtype':'torch.bfloat16'}
            for key in ('parameter_'+str(i),'optimizer_'+str(i)+'_exp_avg','optimizer_'+str(i)+'_exp_avg_sq','optimizer_'+str(i)+'_step'):
                step=key.endswith('_step');declared=dict(common)
                if key.startswith('optimizer'):declared['optimizer_key']=key.split('_',2)[2]
                if step:declared.update(local_shape=[],global_shape=[],dtype='torch.float32',distributed=False)
                metadata['tensors'][key]=declared
                record['tensors'][key]={'shape':declared['local_shape'],'dtype':'F32' if step else 'BF16','finite':True,**({'scalar':15} if step else {})}
        check('real validate_state all220 AdamN15 scalars',lambda:validate(record,metadata,names,geometry,0))
        record['tensors']['optimizer_219_step']['scalar']=6
        check('real validate_state stale Adam6 rejects',lambda:rejects(lambda:validate(record,metadata,names,geometry,0)))
        runtime={'runtime_metadata_closure_passed':True,'mode':'integration','actual_productive_updates':6,'actual_original_batch_indices':list(range(6)),'source_runtime_counts_and_cleanup_passed':True,'job_label':'synthetic','qualification':m.QUAL,'executed_training_source_sha256':prep['source_check']['executed_training_source_sha256']}
        rp=directory/'runtime.json';rp.write_text(json.dumps(runtime));rr=pin(rp)
        finite={'tensor_integrity_passed':True,'actual_productive_updates':6,'metadata_closure':rr,'job_label':'synthetic','single_full_payload_pass':True,'all1320_Adam_step_scalars_exactlyN':True,'all_Adam_second_moments_nonnegative':True,'terminal_matches_ordered_six_local_parameter_shards':True,'qualification':f.QUAL}
        fp=directory/'finite.json';fp.write_text(json.dumps(finite));fr=pin(fp)
        check('real prerequisite constructor exact successful integration schema',lambda:require(f.integration_prerequisite(rr,fr)['schema']=='root_actual_sustained_integration_prerequisite_v2','Expected worker gate schema'))
        finite['actual_productive_updates']=5;fp.write_text(json.dumps(finite));fr=pin(fp)
        check('real prerequisite wrongN rejects',lambda:rejects(lambda:f.integration_prerequisite(rr,fr)))
    require(not any(name.split('.')[0] in ('torch','triton','numpy','cupy','transformers','safetensors') for name in sys.modules),'No framework imported')
    result={'schema':'sft31_continuous_reader_source_and_tiny_fixture_proof_v3','passed':True,'checks':checks,'check_count':len(checks),'elapsed_seconds':time.monotonic()-started,'logical_source_and_actual_small_metadata_bytes':logical_bytes,'pins':pins,'synthetic_payload_scope':'Only tiny stdlib-created IEEE word fixtures; zero retained/model tensor payload bytes','actual_runtime_close_executed':False,'source_registry_archive_reads':0,'GPU_calls':0,'framework_imports':0,'qualification':m.QUAL}
    output=H/(P+'reader-proof-v3.json')
    with output.open('x') as out:out.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('passed','check_count','elapsed_seconds','logical_source_and_actual_small_metadata_bytes')}));signal.alarm(0)

if __name__=='__main__':main()
