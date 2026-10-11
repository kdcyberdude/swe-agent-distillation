#!/usr/bin/env python3
"""Source-only authority, native dispatch, graph registration, retirement controls."""
import ast,copy,hashlib,json,resource,time,types,sys,os,builtins
from contextlib import contextmanager
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe')
P=ROOT/'benchmarks/training_perf/research/grpo31-native-TP2-peer-probe-prep-resume-20261011-'
V=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
GATES=[]; NEGATIVES=[]; SOURCES={}

def source(p):
    b=Path(p).read_bytes(); SOURCES[str(p)]={'bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()}; return b.decode()

def gate(name,ok):
    assert ok,name; GATES.append(name)

def negative(name,f):
    try: f()
    except (ValueError,AssertionError): NEGATIVES.append(name)
    else: raise AssertionError(name)

def native(file,cls,name,ns):
    s=source(V/file); t=ast.parse(s); c=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name==cls); n=next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile('from __future__ import annotations\n'+ast.get_source_segment(s,n).lstrip(),'native:'+str(V/file)+':'+str(n.lineno),'exec'),ns); return ns[name]

def main():
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3)); started=time.monotonic()
    worker=Path(str(P)+'worker-v1.py'); s=source(worker); ast.parse(s); compile(s,str(worker),'exec')
    w={'__name__':'_CPU_source_only','__file__':str(worker)}; exec(compile(s,str(worker),'exec'),w)
    w['pin']=lambda p:{'bytes':1,'sha256':'a'*64}
    now=100; refs={k:{'path':'/root/'+k+'.json','bytes':1,'sha256':'b'*64} for k in ('lease','owner','cost','source_review','libraries')}
    d=dict(schema='grpo31_native_TP2_peer_probe_root_permit_v1',root_authorized=True,pair_UUIDs=w['PAIR'],physical_GPUs=[0,1],excluded_GPU=6,limits=w['LIMITS'],preparation=dict(path=str(w['PREP']),bytes=1,sha256='a'*64),worker=dict(path=str(worker),bytes=1,sha256='a'*64),boot_id='testboot',issued_unix=90,expires_unix=160,torchrun_parent_pid=111,torchrun_parent_start_ticks=222,job_label='native_tp2_peer_probe',diagnostic_only=True,no_model=True,no_CPU_tensor_transport=True,result_directory=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/native_tp2_peer_probe/worker'),**refs)
    check=lambda x:w['authority'](x,{'job_label':'native_tp2_peer_probe'},now,'testboot',0,111,222)
    gate('root exact pair/source/cost/current parent positive',check(d) is d)
    for key in ['root_authorized','pair_UUIDs','physical_GPUs','excluded_GPU','limits','preparation','worker','boot_id','issued_unix','expires_unix','torchrun_parent_pid','torchrun_parent_start_ticks','job_label','diagnostic_only','no_model','no_CPU_tensor_transport','result_directory']:
        bad=copy.deepcopy(d); bad.pop(key); negative('missing authority '+key,lambda bad=bad:check(bad))
    for key in refs:
        bad=copy.deepcopy(d); bad.pop(key); negative('missing root evidence '+key,lambda bad=bad:check(bad))
    for value in [w['PAIR'][::-1],w['PAIR']+["GPU6"]]:
        bad=copy.deepcopy(d); bad['pair_UUIDs']=value; negative('wrong/reordered visible pair',lambda bad=bad:check(bad))
    class Tensor:
        def __init__(self,n,b=2,dtype='bf16',contiguous=True): self.n=n;self.b=b;self.dtype=dtype;self.contiguous=contiguous
        def numel(self): return self.n
        def element_size(self): return self.b
        def clone(self):return self
    torch=types.SimpleNamespace(float32='fp32',float16='fp16',bfloat16='bf16')
    ns={'torch':torch,'is_weak_contiguous':lambda t:t.contiguous}
    should=native('distributed/device_communicators/custom_all_reduce.py','CustomAllreduce','should_custom_ar',ns)
    ca=types.SimpleNamespace(disabled=False,world_size=2,fully_connected=False,max_size=8*1024**2)
    gate('actual world2 PCIe native dtype/size gate',all(should(ca,Tensor(r*5376,b,dt))==(r<1024) for r in [1,2,1024] for b,dt in [(2,'bf16'),(4,'fp32')]))
    gate('strict 8MiB equality excluded',not should(ca,Tensor(4*1024**2)))
    gate('unaligned/noncontiguous/integer excluded',not should(ca,Tensor(3)) and not should(ca,Tensor(5376,contiguous=False)) and not should(ca,Tensor(5376,dtype='int32')))
    events=[]
    torch.distributed=types.SimpleNamespace(all_reduce=lambda t,**k:events.append('TORCH_NCCL'))
    torch.ops=types.SimpleNamespace(vllm=types.SimpleNamespace(all_reduce_symmetric_with_copy=lambda t:t))
    ns={'torch':torch,'should_nccl_symm_mem_allreduce':lambda *a:False}
    ar=native('distributed/device_communicators/cuda_communicator.py','CudaCommunicator','all_reduce',ns)
    ca.custom_all_reduce=lambda t:(events.append('CUSTOM'),t)[1]; ca.should_custom_ar=lambda t:should(ca,t)
    nccl=types.SimpleNamespace(disabled=False,world_size=2,all_reduce=lambda t:(events.append('PYNCCL'),t)[1])
    comm=types.SimpleNamespace(fi_ar_comm=None,qr_comm=None,fi_pcie_ipc_ar_comm=None,aiter_ar_comm=None,use_aiter_allreduce=False,ca_comm=ca,symm_mem_comm=None,pynccl_comm=nccl,device_group='NCCL')
    for n,expected in [(5376,'CUSTOM'),(2*5376,'CUSTOM'),(1024*5376,'PYNCCL')]:
        events.clear(); out=ar(comm,Tensor(n)); gate('actual dispatcher '+str(n),events==[expected])
    nccl.disabled=True; events.clear(); ar(comm,Tensor(1024*5376)); gate('actual native Torch NCCL fallback',events==['TORCH_NCCL']);nccl.disabled=False
    trace,restore=w['observer'](comm,torch); start=len(trace); ar(comm,Tensor(5376)); gate('observer native successful return exact CUSTOM',w['successful_backend'](trace,start)=='CUSTOM')
    start=len(trace); ar(comm,Tensor(1024*5376)); gate('observer native successful return exact PYNCCL',w['successful_backend'](trace,start)=='PYNCCL')
    saved=restore[0][2];w['restore_observer'](restore); gate('callback restoration identity',getattr(restore[0][0],restore[0][1]) is saved)
    negative('observer ambiguous successful paths',lambda:w['successful_backend'](['CUSTOM','PYNCCL'],0))
    # Execute the exact installed context manager; only graph registration is a descriptor.
    ns={'contextmanager':contextmanager}; cap=contextmanager(native('distributed/device_communicators/custom_all_reduce.py','CustomAllreduce','capture',ns))
    joins=[]; c=types.SimpleNamespace(_IS_CAPTURING=False,disabled=False,register_graph_buffers=lambda:joins.append('registered'))
    with cap(c): gate('native graph capture flag armed',c._IS_CAPTURING)
    gate('native graph registration after capture',not c._IS_CAPTURING and joins==['registered'])
    try:
        with cap(c): raise ValueError('primary')
    except ValueError as e: gate('native failed capture preserves primary and registers finally',str(e)=='primary' and joins==['registered','registered'] and not c._IS_CAPTURING)
    calls=[]; mocktorch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=lambda:calls.append('device')),distributed=types.SimpleNamespace(barrier=lambda **k:calls.append('peer')))
    group=types.SimpleNamespace(cpu_group='gloo',destroy=lambda:calls.append('destroy')); comm=types.SimpleNamespace(ca_comm=types.SimpleNamespace(close=lambda:calls.append('close')))
    graphs=[1];w['retire'](mocktorch,group,graphs,comm,[]);gate('two joins precede graph and IPC retirement',calls==['device','peer','close','destroy'] and graphs==[])
    for where in ['device','peer']:
        calls=[]; graphs=[1]
        def fail():raise ValueError('failed join')
        mocktorch.cuda.synchronize=fail if where=='device' else lambda:calls.append('device')
        mocktorch.distributed.barrier=lambda **k:fail() if where=='peer' else calls.append('peer')
        negative('failed '+where+' join retains graph/storage',lambda:w['retire'](mocktorch,group,graphs,comm,[]));gate('no retire after failed '+where,graphs==[1] and 'close' not in calls and 'destroy' not in calls)
    oldargv=sys.argv; oldenv=os.environ.get('GRPO31_TP2_PEER_PROBE'); sys.argv=[str(worker),'--permit','/never/open','--permit-bytes','1','--permit-sha256','a'*64]; os.environ.pop('GRPO31_TP2_PEER_PROBE',None)
    imports=[]; original_import=builtins.__import__
    def restricted(name,*a,**k):
        if name.startswith(('torch','vllm')): imports.append(name);raise AssertionError('Forbidden framework import')
        return original_import(name,*a,**k)
    try:
        negative('actual physical __main__ default-off before metadata/framework',lambda:exec(compile(s,str(worker),'exec'),{'__name__':'__main__','__file__':str(worker),'__builtins__':dict(vars(builtins),__import__=restricted)}))
        gate('physical default-off framework import count zero',imports==[])
    finally:
        sys.argv=oldargv
        if oldenv is not None:os.environ['GRPO31_TP2_PEER_PROBE']=oldenv
    tree=ast.parse(s); imp=[n.lineno for n in ast.walk(tree) if isinstance(n,(ast.Import,ast.ImportFrom)) and ((getattr(n,'module','') or '').startswith(('torch','vllm')) or any(a.name=='torch' or a.name.startswith('vllm') for a in n.names))]
    execute_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute');gate('framework imports restricted to execute after preflight',all(execute_node.lineno<=i<=execute_node.end_lineno for i in imp))
    gate('default-off source guard remains',"args.run and os.environ.get('GRPO31_TP2_PEER_PROBE')=='1'" in s)
    # Tiny dyadic represented values preserve exact two-term addition; no GPU result is asserted.
    gate('two-term scalar reference represented inputs',sum([121/128,-121/128])==0 and sum([122/128,-120/128])==2/128)
    result={'schema':'grpo31_native_TP2_peer_probe_source_proof_v1','passed':True,'source_review_passed':False,'gates':GATES,'negatives':NEGATIVES,'source_sha256':SOURCES,'framework_imports':0,'GPU_actions':0,'payload_DSO_header_archive_trace_reads':0,'wall_seconds':time.monotonic()-started,'max_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'collaborators':'RAM authority/pins and tensor/group/backend/graph-registration descriptors. Actual unchanged installed AST dispatch/gate/capture bodies executed; no actual CUDA custom op, graph, IPC or NCCL compatibility claim.','runtime_holds':['root pair/lease/owner/cost/library authority','independent source review','actual installed backend choice/direct visibility/capture/cleanup','optional backend binary closure','TP2 actor/fit/numerical/fullcycle/quality']}
    out=Path(str(P)+'proof-v1.json')
    with out.open('x') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps({'passed':True,'gates':len(GATES),'negatives':len(NEGATIVES),'source_bytes':sum(x['bytes'] for x in SOURCES.values()),'wall_seconds':result['wall_seconds']}))
if __name__=='__main__':main()
