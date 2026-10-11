"""Passive rank5 CPU/CUDA Adam1 profile. Zero tensor operands retained/exported."""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import resource
from types import CodeType, FunctionType

HERE=Path(__file__).resolve().parent
TRACE_CAP=1536*2**20

def require(value,message):
    if not value:raise ValueError(message)

def phase_source(source):
    before='with storage, torch.profiler.record_function("SFT/forward"):'
    after='with storage, _numerical_capture.phase("forward"), torch.profiler.record_function("SFT/forward"):'
    require(source.count(before)==1,'Exact native forward phase')
    return source.replace(before,after,1)

def code_named(code,name):
    found=[]
    def visit(c):
        if c.co_name==name:found.append(c)
        for x in c.co_consts:
            if isinstance(x,CodeType):visit(x)
    visit(code)
    require(len(found)==1,'Unique current nested function '+name)
    return found[0]

class Capture:
    def __init__(self,arm,plan,output,example):
        require(arm=='candidate','Current placement/replay arm only')
        self.plan,self.output,self.example=plan,Path(output),example
        self.marker_value=None;self.exported=False;self.prof=None;self.hooks=[];self.cell_hook=None
        self.counts={};self.phases=[];self.stopped=False
    def install(self,policy,runtime):
        import torch
        import gemma_tiled_efficient_training_v8 as native
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as registry
        self.torch,self.runtime,self.policy=torch,runtime,policy
        self.selected=runtime.rank==5
        if not self.selected:return
        centered=inspect.getclosurevars(registry[native.NAME]).nonlocals['Centered']
        self.owner=inspect.getclosurevars(centered.forward).nonlocals['owner']
        require(self.owner.private.tiled_attention_forward is registry[native.NAME] and not self.owner.closed,'Live current Owner')
    def wrap(self,owner,name,label):
        old=getattr(owner,name)
        def call(*args,**kwargs):
            self.counts[label]=self.counts.get(label,0)+1
            with self.torch.profiler.record_function('CURRENT/'+label):return old(*args,**kwargs)
        had=name in vars(owner)
        setattr(owner,name,call);self.hooks.append((owner,name,old,call,had))
    def start(self):
        require(self.prof is None and self.owner.step==1,'One productive Adam1 profile after reset')
        # Reuse the exact reviewed gQ label transformation while preserving every
        # original closure cell, ledger, packed kernel and empty-fill wrapper.
        p=HERE/'sft31-current-local-keysplit-operation-prep-resume-20261011-profile-scope-v1.py'
        ns={'__file__':str(p),'__name__':'current_gQ_source_labels'}
        exec(compile(p.read_bytes(),str(p),'exec'),ns)
        original=ns['provider']().render(); changed=ns['render']()
        require(ns['inverse'](changed)==original,'Whole current gQ label inverse')
        wrapped=self.owner.core.vjp
        cells=dict(zip(wrapped.__code__.co_freevars,wrapped.__closure__))
        cell=cells['function'];actual=cell.cell_contents
        native_code=code_named(compile(original,str(p),'exec'),'vjp')
        labeled_code=code_named(compile(changed,str(p),'exec'),'vjp')
        require(actual.__code__.co_code==native_code.co_code and actual.__code__.co_freevars==native_code.co_freevars
            and actual.__code__.co_names==native_code.co_names,'Actual current fused-pack VJP code and closure')
        mapping=dict(zip(actual.__code__.co_freevars,actual.__closure__))
        new=FunctionType(labeled_code,actual.__globals__,actual.__name__,actual.__defaults__,tuple(mapping[n] for n in labeled_code.co_freevars))
        cell.cell_contents=new;self.cell_hook=(cell,actual,new)
        self.wrap(self.owner.core,'forward','attention_forward')
        self.wrap(self.owner.core,'vjp','attention_VJP')
        # Operators carry individual CUDA launch correlation, including equal,
        # reconstruction/projection, NCCL and cudaDevice/StreamSynchronize.
        for name,module in self.policy.named_modules():
            if name.rsplit('.',1)[-1] in ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj','mlp'):
                self.wrap(module,'forward','module/'+name)
        self.wrap(self.torch,'equal','represented_input_equal')
        self.wrap(self.torch.cuda,'synchronize','device_synchronize')
        self.wrap(self.torch.distributed,'all_gather_into_tensor','all_gather_into_tensor')
        cpu=['USER_ANNOTATION','EXTERNAL_CORRELATION']
        cuda=['CONCURRENT_KERNEL','GPU_MEMCPY','GPU_MEMSET','CUDA_RUNTIME','CUDA_DRIVER','GPU_USER_ANNOTATION','OVERHEAD']
        config=self.torch._C._profiler._ExperimentalConfig(trace_only=True,disable_external_correlation=False,capture_overload_names=False,enable_cuda_sync_events=True)
        self.prof=self.torch.profiler.profile(activities=[{self.torch.profiler.ProfilerActivity.CPU:cpu},{self.torch.profiler.ProfilerActivity.CUDA:cuda}],record_shapes=False,profile_memory=False,with_stack=False,with_flops=False,experimental_config=config)
        self.prof.__enter__()
    def marker(self,step,batch,digest,initial_sha,targets):
        if step==0:return
        b=self.plan['original_corpus']['batches'][0]
        require(step==1 and batch==0 and digest==b['sha256'] and targets==b['global_target_tokens'],'Original Adam1 objective')
        self.marker_value=[step,batch,digest,initial_sha,targets]
    @contextmanager
    def phase(self,name):
        self.phases.append(name)
        if self.selected and self.marker_value is not None:self.start()
        yield
    def restore(self):
        for owner,name,old,new,had in reversed(self.hooks):
            require(getattr(owner,name) is new,'Owned passive hook')
            if had:setattr(owner,name,old)
            else:delattr(owner,name)
        self.hooks=[]
        if self.cell_hook:
            cell,old,new=self.cell_hook
            require(cell.cell_contents is new,'Owned gQ closure hook');cell.cell_contents=old;self.cell_hook=None
        if self.prof is not None and not self.stopped:
            self.prof.__exit__(None,None,None);self.stopped=True
    def export(self,parameters,parameter_names,optimizer,output,rank):
        require(self.runtime.done and self.runtime.completed_updates==1 and self.marker_value is not None,'Genuine completed Adam1')
        self.restore()
        require(len(parameters)==220 and all(int(optimizer.state[p]['step'].item())==1 for p in parameters),'All220 original Adam counters')
        trace=None
        if self.selected:
            require(all(self.counts.get(k)==v for k,v in {'attention_forward':120,'attention_VJP':60}.items()),'Whole current attention coverage')
            target=self.output/'rank5.current.trace.json'
            require(not target.exists(),'Create-only trace')
            limits=resource.getrlimit(resource.RLIMIT_FSIZE)
            try:
                resource.setrlimit(resource.RLIMIT_FSIZE,(TRACE_CAP,limits[1]))
                self.prof.export_chrome_trace(str(target))
            finally:resource.setrlimit(resource.RLIMIT_FSIZE,limits)
            require(target.stat().st_size<=TRACE_CAP,'Trace cap')
            trace={'path':str(target),'bytes':target.stat().st_size}
        row=dict(schema='sft31_current_passive_profile_v1',rank=rank,actual_productive_updates=1,
            marker=self.marker_value,original_example=self.example,counts=self.counts,trace=trace,
            tensor_clone_bytes=0,profile_rank=5,qualification={k:False for k in ('numerical','quality','performance','gain')},
            observer_overhead_included=True,profile_scope='Adam1 forward entry through native final training synchronization; export and optimizer counter reads excluded')
        with (self.output/f'rank{rank}.profile.json').open('x') as f:json.dump(row,f,indent=2)
        self.exported=True

def verify(active,plan,arm,worker):
    require(arm=='candidate','Current arm')
    for rank in range(6):
        p=active/f'rank{rank}.profile.json'
        require(p.stat().st_size<65536,'Bounded rank metadata')
        row=json.loads(p.read_text())
        require(row['rank']==rank and row['actual_productive_updates']==1 and row['tensor_clone_bytes']==0
            and row['marker'][2]==plan['original_corpus']['batches'][0]['sha256'],'Original batch, rank and Adam1')
        require(all(v is False for v in row['qualification'].values()),'Diagnostic only')
        if rank==5:
            trace=active/'rank5.current.trace.json'
            require(all(row['counts'].get(k)==v for k,v in {'attention_forward':120,'attention_VJP':60}.items()) and row['trace']['path']==str(trace)
                and trace.stat().st_size==row['trace']['bytes']<=TRACE_CAP,'Exact bounded complete attention trace')
