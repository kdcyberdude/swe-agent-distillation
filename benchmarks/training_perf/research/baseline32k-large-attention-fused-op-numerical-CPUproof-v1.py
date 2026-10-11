"""Bounded CPU metadata/interface proof; no native authority, Torch or payload."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'


def load(name):
    path=HERE/(PREFIX+name)
    spec=importlib.util.spec_from_file_location('private_numerical_proof_'+name.replace('.','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    began=time.monotonic();worker=load('numerical-worker-v1.py');controller=load('numerical-controller-v1.py')
    checks=[];rejected=0
    def check(ok,name):
        if not ok:raise AssertionError(name)
        checks.append(name)
    def rejects(call,name):
        nonlocal rejected
        try:call()
        except (ValueError,KeyError):rejected+=1;return
        raise AssertionError('Mutation accepted: '+name)
    def row(label):
        start,end=(31744,32000) if label=='full256' else (32000,32212)
        tensors={}
        for name in ('ds_high','ds_low','p_high','p_low','q','incoming'):
            shape=[8,end-start,512 if name in ('q','incoming') else end]
            tensors[name]=dict(path=str(HERE/'CPU_only_metadata_fixture'/(label+'.'+name+'.bf16')),
                sha256='a'*64,bytes=2*__import__('math').prod(shape),shape=shape,dtype='BF16',byte_order='little',
                original_strides=[shape[1]*shape[2],shape[2],1],GPU_repacking=False)
        return dict(label=label,query_start=start,query_end=end,key_start=0,key_end=end,total_tokens=32212,
            layer_idx=59,query_head_range=[24,32],KV_head=3,query_scale=1.0,window=None,groups=8,dim=512,
            actual_original_VJP=True,incoming_provenance='Original real masked-loss warmup backward before Adam; CPU metadata fixture only.',tensors=tensors)
    rows=[row('full256'),row('tail')]
    for r in rows:check(worker.validate_record(r) is r,'Actual full/tail represented geometry: '+r['label'])
    for key,value in [('actual_original_VJP',False),('total_tokens',32768),('layer_idx',58),
            ('query_head_range',[0,8]),('KV_head',0),('query_scale',.1),('window',1024),('groups',2),
            ('dim',256),('key_start',1),('key_end',31999),('query_start',31743),('incoming_provenance','synthetic')]:
        r=copy.deepcopy(rows[0]);r[key]=value;rejects(lambda r=r:worker.validate_record(r),key)
    for key,value in [('dtype','FP32'),('byte_order','big'),('GPU_repacking',True),('shape',[8,256,31999]),
            ('bytes',1),('sha256','invalid'),('original_strides',[1,0,1])]:
        r=copy.deepcopy(rows[0]);r['tensors']['ds_high'][key]=value
        rejects(lambda r=r:worker.validate_record(r),'operand '+key)
    check(rejected==20,'Twenty changed native geometry/representation contracts rejected')
    payload={i['path']:i['sha256'] for r in rows for i in r['tensors'].values()}
    prep=dict(default_off=True,dispatch_allowed=False,reserved_gpus=list(range(6)),active_compute_physical_gpu=2,
        physical6_excluded=True,GPU_UUIDs=['GPU-'+str(i) for i in range(6)],execution=worker.EXECUTION,
        timeout_seconds=120,policy=worker.operation.POLICY,cost=worker.operation.LIMITS,fixture_records=rows,
        fixture_manifest=dict(path=str(HERE/'CPU_only_metadata_fixture/manifest.json'),sha256='b'*64),
        fixture_payload_sha256=payload,fixture_stable_stat={p:[1,2,3,4,5] for p in payload},
        payload_bytes=sum(i['bytes'] for r in rows for i in r['tensors'].values()))
    admitted=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,admitted) is admitted,'RAM-only protected metadata accepted; no authority issued')
    for key,value in [('active_compute_physical_gpu',0),('reserved_gpus',[2]),('physical6_excluded',False),
            ('timeout_seconds',121),('payload_bytes',2**30+1),('GPU_UUIDs',['GPU-0']*6),
            ('execution',dict(worker.EXECUTION,worker_seconds=900)),('fixture_records',[rows[0],rows[0]]),
            ('fixture_payload_sha256',{}),('fixture_stable_stat',{})]:
        p=copy.deepcopy(prep);p[key]=value;a=dict(p,default_off=False,dispatch_allowed=True,root_admission=admitted['root_admission'])
        rejects(lambda p=p,a=a:worker.validate_plan(p,a),'scope '+key)
    a=copy.deepcopy(admitted);a['policy']['relative_L2_max']=.5
    rejects(lambda:worker.validate_plan(prep,a),'changed protected policy')
    check(rejected==31,'All eleven resource/fixture/policy mutations rejected')
    original_sha,original_queue=worker.sha,worker.queue_sources
    worker.sha=lambda p:'actual-reference-identity';worker.queue_sources=lambda p:{'actual-source':'identity'}
    output=HERE/'CPU_only_metadata_output'
    launch=dict(pid=10,controller_pid=20,command=['native-worker'],plan_sha256='actual-reference-identity')
    job=dict(source_sha256={'actual-source':'identity'},gpus=list(range(6)),label='test-metadata')
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    root=dict(pid=20,job_sha256='actual-reference-identity',source_sha256=job['source_sha256'],
        uuids=prep['GPU_UUIDs'],gpus=list(range(6)),boot_id=boot)
    plan=dict(prep,job_label='test-metadata')
    worker.identity_gate(plan,output,launch,root,job,10,20,['native-worker'],boot)
    for key,value in [('pid',11),('controller_pid',21),('command',['different']),('plan_sha256','changed')]:
        l=dict(launch,**{key:value});rejects(lambda l=l:worker.identity_gate(plan,output,l,root,job,10,20,['native-worker'],boot),key)
    controller.worker.sha=worker.sha;controller.worker.queue_sources=worker.queue_sources
    root['command']=['native-controller'];root['pid']=30
    controller.root_identity(plan,output,root,job,30,['native-controller'])
    for key,value in [('pid',31),('command',['different']),('gpus',[2]),('source_sha256',{})]:
        r=dict(root,**{key:value});rejects(lambda r=r:controller.root_identity(plan,output,r,job,30,['native-controller']),key)
    worker.sha,worker.queue_sources=original_sha,original_queue
    check(rejected==39,'Actual child and queued parent identity seams reject eight mutations')
    check('FunctionType' in worker.admission.__code__.co_names and 'native' in worker.admission.__code__.co_names,
        'Original admission code is reused through private scope')
    with tempfile.TemporaryDirectory(prefix='fused-numerical-CPU-',dir='/tmp') as directory:
        path=Path(directory)/'tiny-byte-reader-fixture';path.write_bytes(b'cpu-byte-identity')
        item=dict(path=str(path),bytes=path.stat().st_size,sha256=worker.sha(path))
        p=dict(fixture_stable_stat={str(path):worker.stable_stat(path)})
        check(worker.read_operand(item,p)==b'cpu-byte-identity','One-pass byte identity/stat reader on tiny CPU bytes only')
        rejects(lambda:worker.read_operand(dict(item,sha256='0'*64),p),'changed byte identity')
    paths=[HERE/(PREFIX+n) for n in ('numerical-worker-v1.py','numerical-controller-v1.py',
        'numerical-PREP-build-v1.py','numerical-CPUproof-v1.py','contraction-v1.py','candidate-v1.py')]
    for path in paths:ast.parse(path.read_text(),filename=str(path))
    check(True,'Six actual source files parse without importing frameworks')
    for name in ('numerical-worker-v1.py','numerical-controller-v1.py'):
        command=[sys.executable,str(HERE/(PREFIX+name))]
        for suffix in ([],['--help']):
            result=subprocess.run(command+suffix,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1'),
                capture_output=True,text=True,timeout=10)
            check(result.returncode==0 and (bool(suffix) or json.loads(result.stdout)['GPU_calls']==0),name+' defaultoff/help '+str(suffix))
    check('torch' not in sys.modules and 'triton' not in sys.modules,'No framework imported by actual interface proof')
    proof=dict(schema='baseline32k_large_fused_KV_numerical_CPUproof_v1',passed=True,checks=len(checks),
        rejected_mutations=rejected,check_names=checks,seconds=time.monotonic()-began,
        source_sha256={str(p):worker.sha(p) for p in paths},GPU_calls=0,framework_imports=0,
        actual_fixture_payload_reads=0,authority_or_dispatch_calls=0,
        RAM_metadata_identity_stubs=True,tiny_CPU_byte_reader_fixture_bytes=17,
        unknown=['Actual CUDA compilation/instructions/errors/runtime and nonzero real incoming fixture',
            'Whole attention/training/minute/full600 performance and numerical/training quality qualification'])
    destination=HERE/(PREFIX+'numerical-CPUproof-v1.json')
    worker.write(destination,proof)
    print(json.dumps({k:proof[k] for k in ('passed','checks','rejected_mutations','seconds','GPU_calls','framework_imports')}))


if __name__=='__main__':main()
