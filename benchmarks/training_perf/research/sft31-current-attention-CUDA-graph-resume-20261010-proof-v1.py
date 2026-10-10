"""CPU-only targeted graph-owner/real admission contract proof; no framework import."""
from contextlib import contextmanager
import copy
import ast
import builtins
import symtable
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-attention-CUDA-graph-resume-20261010-'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def ref(path):
    data=Path(path).read_bytes();return dict(path=str(path),bytes=len(data),sha256=hashlib.sha256(data).hexdigest())

def flags(t):
    return [t.det,t.warn,t.backends.cuda.matmul.allow_tf32,t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,t.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]

def restore(t,wanted):
    t.det,t.warn=wanted[:2]
    m=t.backends.cuda.matmul;m.allow_tf32,m.allow_bf16_reduced_precision_reduction,m.allow_fp16_reduced_precision_reduction=wanted[2:]
    return [{'type':'RuntimeError','message':'synthetic secondary restore'}] if t.fail_restore else []

class Tensor:
    serial=0
    def __init__(self,shape,stride=None,value=1):
        self.shape=tuple(shape);self.dtype='BF16';self.device='cuda0';self.value=value
        if stride is None:
            stride=[];n=1
            for d in reversed(shape):stride.insert(0,n);n*=d
        self._stride=tuple(stride);Tensor.serial+=1;self.ptr=Tensor.serial
    def stride(self):return self._stride
    def numel(self):
        n=1
        for d in self.shape:n*=d
        return n
    def element_size(self):return 2
    def copy_(self,x):self.value=x.value;return self
    def clone(self):return Tensor(self.shape,self._stride,self.value)
    def data_ptr(self):return self.ptr

class Stream:
    def __init__(self):self.waits=[]
    def wait_stream(self,x):self.waits.append(('stream',x))
    def wait_event(self,x):self.waits.append(('event',x))
    def synchronize(self):pass

class Event:
    def __init__(self,**kwargs):self.recorded=False
    def record(self,stream):self.recorded=True
    def synchronize(self):assert self.recorded
    def elapsed_time(self,other):assert self.recorded and other.recorded;return 1.

class CUDA:
    def __init__(self,t):self.t=t;self.current=Stream();self.active_graph=None
    def Stream(self):return Stream()
    def current_stream(self):return self.current
    def Event(self,**kwargs):return Event(**kwargs)
    @contextmanager
    def stream(self,x):yield
    @contextmanager
    def graph(self,g,**kwargs):
        assert kwargs['capture_error_mode']=='global' and 'pool' not in kwargs
        self.active_graph=g
        try:yield
        finally:self.active_graph=None
    def CUDAGraph(self):
        cuda=self
        class Graph:
            def __init__(self):self.callback=None
            def replay(self):
                if cuda.t.fail_replay:raise ValueError('synthetic replay primary')
                assert self.callback is not None;self.callback()
            def reset(self):
                if cuda.t.fail_reset:raise OSError('synthetic reset secondary')
        return Graph()

class Torch:
    def __init__(self):
        self.det=self.warn=False;self.fail_restore=self.fail_replay=self.fail_reset=False
        self.backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False,allow_bf16_reduced_precision_reduction=False,allow_fp16_reduced_precision_reduction=False)))
        self.utils=SimpleNamespace(deterministic=SimpleNamespace(fill_uninitialized_memory=True))
        self.cuda=CUDA(self);self.profiler=SimpleNamespace(record_function=self.no_grad)
    def use_deterministic_algorithms(self,a,warn_only=False):self.det,self.warn=a,warn_only
    @contextmanager
    def no_grad(self,*args):yield
    def empty_strided(self,shape,stride,**kwargs):return Tensor(shape,stride,0)

class Core:
    def __init__(self,t,c):self.t=t;self.c=c;self.ledger={k:0 for k in c.FULL_LEDGER};self.calls=[]
    def validate(self,q,k,v,go=None,window=None):assert window is None
    def call(self,label,args):
        assert flags(self.t)==[True,False,False,False,False]
        self.calls.append(label)
        keys=('forward_mm',) if label=='forward' else ('backward_mm','analytic_one_key_rows','KV_group_adds','outer_KV_adds')
        count=24 if label=='forward' else 288
        for k in keys:self.ledger[k]+=self.c.FULL_LEDGER[k]
        for k in ('FP32_output_mm','BF16_input_mm'):self.ledger[k]+=count
        shapes=((1,1924,32,512),) if label=='forward' else tuple(x.shape for x in args[:3])
        values=tuple(Tensor(shape,value=sum(x.value for x in args)) for shape in shapes)
        graph=self.t.cuda.active_graph
        if graph is not None:
            def replay():
                for value in values:value.value=sum(x.value for x in args)
            graph.callback=replay
        return values[0] if label=='forward' else values
    def forward(self,q,k,v,window):return self.call('forward',(q,k,v))
    def vjp(self,q,k,v,go,window):return self.call('backward',(q,k,v,go))

def make(c):
    t=Torch();core=Core(t,c)
    prep=json.loads((HERE/'sft31-current-attention-centered-BF16-global-resume-20261010-prepare-runner-gpu3-v1.json').read_text())
    metadata=json.loads(Path(prep['metadata']['global']['path']).read_text())
    inputs={n:Tensor(metadata['tensors'][n]['shape'],metadata['tensors'][n]['stride']) for n in ('Q','K','V','gO')}
    return t,core,inputs,c.GraphOwner(t,core,flags,restore,inputs,enabled=True)

def run():
    started=time.monotonic();checks=[]
    def check(ok,name):
        assert ok,name;checks.append(name)
    c=load(HERE/(PREFIX+'candidate-v1.py'),'proof_graph_owner');w=load(HERE/(PREFIX+'worker-v1.py'),'proof_graph_worker')
    old=os.environ.get('CUBLAS_WORKSPACE_CONFIG');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    try:
        t,core,inputs,owner=make(c)
        check(all(owner.static[n].stride()==x.stride() for n,x in inputs.items()) and inputs['Q'].stride()==(31522816,512,16384,1),'actual retained noncontiguous QKV incoming strides joined')
        setup=owner.setup();check(core.calls==['forward','backward','forward','backward'],'real owner side-stream warm and separate captures')
        check(setup['Python_mm_ledger']=={k:2*v for k,v in c.FULL_LEDGER.items()},'ordinary setup ledger')
        eager,etime=owner.operation(replay=False);check(core.ledger==c.EXPECTED_LEDGER,'actual eager 936 Python mm ledger')
        frozen=dict(core.ledger)
        for x in inputs.values():x.value=3
        replay,rtime=owner.operation(replay=True)
        check(core.ledger==frozen and len(core.calls)==6,'actual replay bypasses core calls and ledger')
        check(replay['Y'].value==9 and replay['gQ'].value==12,'actual static recopy refreshes captured outputs')
        check(eager['Y'].value==3 and all(replay[n].data_ptr()!=owner.outputs['forward' if n=='Y' else 'backward'][0 if n=='Y' else ('gQ','gK','gV').index(n)].data_ptr() for n in replay),'fresh output ownership survives replay')
        check(etime['copied_tensor_lengths_bytes']==rtime['copied_tensor_lengths_bytes']==362512384,'actual per-operation mandatory copies')
        closed=owner.close(complete=True)
        check(closed['graph_API_calls']==dict(captures=2,replays=2,resets=2) and closed['regions_restored']==8,'real complete graph owner finish contract')
        check(flags(t)==[False]*5 and not owner.static and not owner.graphs and not owner.outputs,'actual cleanup and immutable fill')
        t,core,inputs,owner=make(c);owner.setup();owner.operation(replay=False);t.fail_replay=True;t.fail_restore=True;t.fail_reset=True
        primary=None
        try:owner.operation(replay=True)
        except ValueError as error:primary=error
        check(primary is not None and str(primary)=='synthetic replay primary','real replay primary retained across restore failure')
        failure=owner.close(primary=primary)
        check(len(failure['secondary_errors'])>=3 and flags(t)==[False]*5,'real cleanup preserves secondary restore/reset errors')
        t,core,inputs,owner=make(c);owner.setup();t.fail_reset=True
        try:owner.close()
        except RuntimeError:check(True,'cleanup-only graph reset rejects')
        else:raise AssertionError('cleanup-only accepted')
        try:c.GraphOwner(t,core,flags,restore,inputs,enabled=False)
        except ValueError:check(True,'actual default-off constructor')
        else:raise AssertionError('default-off accepted')
        # REAL admission API over scalar fixtures, no Torch/payload reads.
        with tempfile.TemporaryDirectory(prefix='graph-contract-') as td:
            temp=Path(td);original_here,original_root=w.HERE,w.ROOT;w.HERE=temp;w.ROOT=temp
            def write(name,d):
                p=temp/name;p.write_text(json.dumps(d));return ref(p)
            meta=write('global.json',dict(contract='same represented scalar fixture'))
            rr=dict(path=str(temp/'never-read-reference.safetensors'),bytes=123,sha256='0'*64)
            original=write('original.json',dict(capture_join=dict(metadata={'global':meta}),numerical_policy=dict(exact='policy')))
            producer=write('producer.json',dict(owned_allocator_cleanup_pass=True,numerical_qualified=False,cases=[dict(kind='global',reference=rr)]))
            provenance=write('provenance.json',dict(capture_provenance_passed=True,root_capture_review_eligible=True))
            sources={x['path']:x['sha256'] for x in (meta,original,producer,provenance)}
            root=write('review.json',dict(source_review_passed=True,reviewed_source_sha256=sources))
            prep=dict(GPU=dict(index=3),default_off=True,dispatch_allowed=False,job_label='private',CUBLAS_WORKSPACE_CONFIG=':4096:8',full_diagnostic_operations=2,setup_complete_operations=2,graph_replay_API_calls=2,metadata={'global':meta},source_sha256=sources,original_reference_AP=original,reference_numerical_policy=dict(exact='policy'),retained_reference_producer=producer,retained_references={'global':rr},capture_provenance=provenance)
            write(PREFIX+'prepare-gpu3-v1.json',prep);ap=temp/(PREFIX+'admitted-gpu3-v1.json');plan=copy.deepcopy(prep);plan.update(default_off=False,dispatch_allowed=True,root_source_admission=root);ap.write_text(json.dumps(plan))
            out=temp/'benchmarks/results/training_perf/gpu_queue/jobs/private/worker'
            check(w.admission(ap,out)==plan,'REAL protected admission/source/math/producer/API namespace')
            controller=load(HERE/(PREFIX+'controller-v1.py'),'proof_graph_controller')
            controller.HERE=temp;controller.ROOT=temp
            mf=controller.manifest(ap)
            check(mf['gpus']==[3] and mf['timeout_seconds']==75 and mf['max_gpu_memory_mib']=={'3':5120}
                and mf['command'][1]==str(temp/(PREFIX+'worker-v1.py')) and mf['command'][-1]=='{output}'
                and mf['source_sha256'][str(ap)]==controller.sha(ap),'REAL controller manifest/resource/command/expanded-source namespace')
            plan['full_diagnostic_operations']=3;ap.write_text(json.dumps(plan))
            try:w.admission(ap,out)
            except ValueError:check(True,'REAL protected operation budget rejects')
            else:raise AssertionError('altered admitted budget accepted')
            w.HERE,w.ROOT=original_here,original_root
        # Actual tiny profile callback source join and async marker policy.
        profile=w.load(HERE/'sft31-current-attention-policy-cost-profile-resume-20261010-v2.py','proof_retained_summary')
        with tempfile.TemporaryDirectory(prefix='graph-summary-') as td:
            trace=Path(td)/'tiny.json'
            trace.write_text(json.dumps({'traceEvents':[
                dict(ph='X',cat='user_annotation',name='graph_replay_forward_total',ts=1,dur=5),
                dict(ph='X',cat='user_annotation',name='graph_replay_backward_total',ts=10,dur=5),
                dict(ph='X',cat='kernel',name='captured_math',ts=2,dur=2,args={'grid':[32,1,1]}),
            ]}))
            summary=w.profile_summary(profile,trace)
            check(summary['GPU_kernel_events']==1 and len(summary['phases'])==2
                and all('Asynchronous' in v['scope'] for v in summary['phases'].values()),'REAL retained summary exact marker/scope adaptation')
        corepath=HERE/'sft31-current-attention-centered-BF16-training-resume-20261010-candidate-v1.py'
        check(ref(corepath)['sha256']=='e4d17b7ad1c99ada847261a1f9090305df59e3ff4e3eae123571d0f998039431','untouched actual generic arithmetic source pin')
        api=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/torch/cuda/graphs.py')
        tree=ast.parse(api.read_text());graph=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='graph')
        ctor=next(n for n in graph.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
        check({'cuda_graph','stream','capture_error_mode'}<={n.arg for n in ctor.args.args},'installed actual graph constructor keyword signature source')
        for module,name in ((c,'candidate-v1.py'),(w,'worker-v1.py')):
            table=symtable.symtable((HERE/(PREFIX+name)).read_text(),name,'exec')
            def scan(t):
                for child in t.get_children():
                    for symbol in child.get_symbols():
                        if symbol.is_global() and symbol.is_referenced():
                            assert symbol.get_name() in vars(module) or hasattr(builtins,symbol.get_name()),(name,child.get_name(),symbol.get_name())
                    scan(child)
            scan(table)
        check(True,'every actual candidate/runner nested global is concretely bound')
    finally:
        if old is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:os.environ['CUBLAS_WORKSPACE_CONFIG']=old
    return dict(schema='CUDA_graph_focused_CPU_contract_proof_v1',passed=True,checks=len(checks),passed_checks=checks,
        seconds=time.monotonic()-started,framework_imports=0,GPU_calls=0,tensor_or_reference_payload_bytes=0,
        standins='CUDA graph/streams/events/tensors/core arithmetic are explicit CPU descriptors; real owner and admission functions executed. No actual capture, graph-pool fit or numerical qualification.',
        source_pins=[ref(HERE/(PREFIX+n)) for n in ('candidate-v1.py','worker-v1.py')])

if __name__=='__main__':
    result=run();out=HERE/(PREFIX+'proof-v1.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=result['passed'],checks=result['checks'],seconds=result['seconds'])))
