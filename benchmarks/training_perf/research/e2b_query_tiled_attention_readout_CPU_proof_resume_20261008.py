"""Tiny synthetic admission/finite/row/header proof; no actual operation arrays."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time
import numpy as np
import e2b_query_tiled_attention_readout_resume_20261008 as r
from sft31_sdpa_fp64_reference_v1 import rounding

HERE=Path(__file__).resolve().parent

def run():
    began=time.monotonic();checks=[]
    def check(name,ok):
        assert ok,name;checks.append({'name':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except (ValueError,KeyError):check(name,True)
        else:check(name,False)
    def write(path,value):path.write_text(json.dumps(value,allow_nan=False)+'\n')
    def link(path):return {'path':str(path),'sha256':r.sha(path)}
    seams=r.read(HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-source-seams-v1.json')
    text=Path(seams['basis']).read_text()
    for a,b in seams['seams']:
        assert a in text,a;text=text.replace(a,b)
    memory=HERE/'e2b_query_tiled_attention_fullmodel_memory_resume_20261008.py'
    check('new memory source exact declared original seams including postfinally restoration',text==memory.read_text())
    tree=ast.parse(memory.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    block=next(n for n in fn.body if isinstance(n,ast.Try))
    check('no completion file written before finally', 'fullmodel-memory-screen.json' not in ast.unparse(block))
    check('restoration identity checked before actual completion receipt',memory.read_text().index('Original attention method/precision flags restoration failed')<memory.read_text().index("write(output / 'fullmodel-memory-screen.json'"))
    prior=r.read(HERE/'e2b-query-tiled-attention-resume-20261008-CPU-proof-v1.json')
    check('reuse earned 43 actual CPU math/source checks unchanged kernel+operation',prior['checks_count']==43 and prior['status']=='PASS'
          and prior['kernel_sha256']==r.sha(HERE/'e2b_query_tiled_attention_resume_20261008.py')
          and prior['operation_worker_sha256']==r.sha(r.WORKER))
    child=subprocess.run([sys.executable,str(Path(r.__file__))],capture_output=True,text=True,check=True,timeout=5)
    check('reader defaultoff before NumPy/data assess',json.loads(child.stdout)=={'dispatch_admitted':False,'GPU_framework_calls':0})
    reject('JSON duplicates rejected',lambda:r.unique([('a',1),('a',2)]))
    ref=np.full((3,256),1.,dtype=np.float64);_,bits,_=rounding(ref)
    check('exact represented finite rows pass all fixed gates',r.summarize(ref,bits)['coordinate_and_each_row_gates_pass'])
    zero=np.zeros((2,256));zb=np.zeros((2,256),dtype=np.uint16);zb[0,0]=1
    m=r.summarize(zero,zb)
    check('exactzero row rejects nonzero subnormal',not m['coordinate_and_each_row_gates_pass'] and m['nonzero_error_on_exact_zero_rows']==1)
    rb=bits.copy();rb[0]=0
    check('eachrow and coordinate failures retain actual outliers',not r.summarize(ref,rb)['coordinate_and_each_row_gates_pass'])
    bad=bits.copy();bad[0,0]=0x7f80
    reject('output nonfinite rejects',lambda:r.summarize(ref,bad))
    badref=ref.copy();badref[0,0]=np.nan
    reject('reference nonfinite rejects',lambda:r.summarize(badref,bits))
    with tempfile.TemporaryDirectory(prefix='tiled-reader-proof-') as raw:
        tmp=Path(raw);payload=bits.tobytes();header={'Y':{'dtype':'BF16','shape':[3,256],'data_offsets':[0,len(payload)]}}
        h=json.dumps(header).encode();f=tmp/'tiny.safetensors';f.write_bytes(struct.pack('<Q',len(h))+h+payload)
        meta={'Y':{'dtype':'BF16','shape':[3,256],'payload_sha256':hashlib.sha256(payload).hexdigest()}}
        check('tiny complete header/fullpayload extent hash accepted',np.array_equal(r.arrays(f,meta)['Y'],bits))
        wrong=copy.deepcopy(meta);wrong['Y']['payload_sha256']='0'*64
        reject('payload source hash rejects',lambda:r.arrays(f,wrong))
        f.write_bytes(f.read_bytes()+b'x');reject('hidden tail rejects',lambda:r.arrays(f,meta))
        job=tmp/'synthetic_tiled_job';(job/'sources').mkdir(parents=True);(job/'worker').mkdir()
        source=tmp/'source.txt';source.write_text('synthetic pinned source\n')
        prepfile=tmp/'prep.json';planfile=tmp/'plan.json';mf=tmp/'manifest.json'
        prep={'dispatch_allowed':False,'default_off':True,'hold_reason':'held','source_sha256':{str(source):r.sha(source)},
            'worker_sha256':r.sha(r.WORKER),'kernel_sha256':r.sha(HERE/'e2b_query_tiled_attention_resume_20261008.py'),
            'cases':r.CASES,'policy':r.POLICY}
        write(prepfile,prep)
        admitted=copy.deepcopy(prep);admitted.update(dispatch_allowed=True,default_off=False,hold_reason=None,root_source_admission={'synthetic':True})
        admitted['source_sha256'][str(prepfile)]=r.sha(prepfile);write(planfile,admitted)
        sources={**admitted['source_sha256'],str(planfile):r.sha(planfile)}
        command=[str(r.ROOT/'benchmarks/.venv/bin/python'),str(r.WORKER),'--run','--plan',str(planfile),'--output','{output}']
        manifest={'label':job.name,'command':command,'source_sha256':sources,'gpus':[1],'cpu_threads':1,'worker_threads':1,
            'max_ram_gib':16,'timeout_seconds':120,'max_gpu_memory_mib':{'1':4096},'kind':'diagnostic','diagnostic_timing':True,'environment':{}}
        write(mf,manifest);write(job/'job.json',manifest)
        actual=[n.replace('{output}',str(job/'worker')) for n in command]
        launch={'job_sha256':r.sha(mf),'command':actual,'source_sha256':sources,'gpus':[1],'uuids':[r.UUID],'cores':[45],
            'environment':{'CUDA_VISIBLE_DEVICES':r.UUID,**{k:'1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')}}}
        receipt={'label':job.name,'command':actual,'gpus':[1],'exit_code':0,'reason':'completed','timed_out':False,'resource_violation':None,'wall_seconds':10.}
        write(job/'launch.json',launch);write(job/'receipt.json',receipt);write(job/'worker/executed-plan.json',admitted)
        for path,digest in sources.items():(job/'sources'/digest).write_bytes(Path(path).read_bytes())
        runtime={'schema':'e2b_query_tiled_attention_operation_v1','completed':True,'worker_sha256':r.sha(r.WORKER),
            'kernel_sha256':admitted['kernel_sha256'],'plan_sha256':r.sha(planfile),'physical_GPU':1,'UUID':r.UUID,'capability':[12,0],
            'CPU_affinity':[45],'torch_threads':1,'precision_flags_all_false':True,'Torch_git':'cf30153c4c131c8164ee7798e5022d810682e2cb',
            'worker_seconds':9.,'peak_RSS_bytes':1000,'peak_reserved_bytes':1000,'final_GPU_used_MiB':100,'baseline_GPU_used_MiB':18,
            'controlled_performance_or_full13187_or_GRPO_or_quality_qualified':False,'automatic_promotion':False,'inherited_leases':[3,4]}
        rt=job/'worker/tiled-attention-operation.json';write(rt,runtime)
        plan={'expected_job_label':job.name,'operation':{'job':str(job),'preparation':link(prepfile),'admitted_plan':link(planfile),
            'manifest':link(mf),'root_metadata':{'root_source_admission':{'synthetic':True}},'root_sources':{}}}
        check('full root-shaped synthetic actual admission passes before arrays',r.admission(plan)[0]==job)
        for field,value,name in [('exit_code',1,'nonzero receipt'),('wall_seconds',121.,'external120 cap'),('timed_out',True,'timeout')]:
            changed={**receipt,field:value};write(job/'receipt.json',changed);reject(name,lambda:r.admission(plan));write(job/'receipt.json',receipt)
        for field,value,name in [('capability',[8,9],'wrong architecture'),('precision_flags_all_false',False,'precision drift'),
                                 ('peak_reserved_bytes',4*2**30,'allocator cap'),('peak_RSS_bytes',17*2**30,'RAM cap'),('CPU_affinity',[44],'foreign CPU'),
                                 ('inherited_leases',[3,3],'duplicate lease'),('automatic_promotion',True,'false scope promotion')]:
            write(rt,{**runtime,field:value});reject(name,lambda:r.admission(plan));write(rt,runtime)
        changed=copy.deepcopy(plan);changed['operation']['root_metadata']={};reject('unsealed root metadata',lambda:r.admission(changed))
        changed=copy.deepcopy(plan);changed['operation']['preparation']['sha256']='0'*64;reject('preparation source changed',lambda:r.admission(changed))
    result={'schema':'e2b_query_tiled_readout_synthetic_source_proof_v1','status':'PASS','checks':checks,'checks_count':len(checks),
        'reader_sha256':r.sha(r.__file__),'memory_worker_sha256':r.sha(memory),'source_seams_sha256':r.sha(HERE/'e2b-query-tiled-attention-fullmodel-memory-resume-20261008-source-seams-v1.json'),
        'prior_CPU_math_proof':link(HERE/'e2b-query-tiled-attention-resume-20261008-CPU-proof-v1.json'),
        'proof_source_sha256':r.sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'actual_GPU_array_or_model_or_framework_imports':0,
        'coverage_limit':'Synthetic full admission and tiny tensors; no actual GPU arrays or numerical outcomes exist/read; prior real TorchCPU tiny math reused unchanged.'}
    out=HERE/'e2b-query-tiled-attention-readout-resume-20261008-CPU-proof-v1.json'
    with out.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':'PASS','checks_count':len(checks),'wall_seconds':result['wall_seconds'],'peak_RSS_bytes':result['peak_RSS_bytes']}))

if __name__=='__main__':run()
