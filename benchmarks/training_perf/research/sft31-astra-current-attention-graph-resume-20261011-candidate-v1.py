"""Default-off graph scheduling around the byte-identical current GF core.

Operation first: two private graphs maximum, explicit preparation, one caller
stream, owned output clones. No tensor arithmetic or precision policy is replaced.
"""
from copy import deepcopy
import hashlib
import importlib.util
import os
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
PROVIDER=HERE/'sft31-current-attention-fused-pack-training-resume-20261010-candidate-v1.py'
PROVIDER_SHA='2812a8e5cba38798340a271f59c6a35d1850974815fb970515067ac6c1a5060c'
LEDGERS=('ledger','packing_ledger','fused_ledger','fill_ledger')
GRAPH_CAP=2
GPU_BYTES_CAP=4*2**30

def require(ok,message):
    if not ok:raise ValueError(message)

def snapshot(core):return {name:deepcopy(getattr(core,name)) for name in LEDGERS}

def restore(core,state):
    for name in LEDGERS:
        value=getattr(core,name);value.clear();value.update(deepcopy(state[name]))

def difference(before,after):
    result={}
    for name in LEDGERS:
        require(before[name].keys()==after[name].keys(),'Fixed original ledger keys')
        result[name]={}
        for key,old in before[name].items():
            new=after[name][key]
            if type(old) is int:
                require(type(new) is int and new>=old,'Monotone original operation counters')
                result[name][key]=new-old
            else:
                require(type(old) is list and type(new) is list and new[:len(old)]==old,'Append-only original fill records')
                result[name][key]=deepcopy(new[len(old):])
    return result

def advance(core,delta,incoming_fill):
    for name in LEDGERS:
        for key,value in delta[name].items():
            target=getattr(core,name)
            if type(value) is int:target[key]+=value
            else:target[key].extend([incoming_fill] if name=='fill_ledger' and key=='incoming' else deepcopy(value))

class Schedule:
    def __init__(self,torch,core):
        self.torch,self.native=torch,core
        self.entries={};self.preparation=[];self.closed=False;self.busy=False;self.failed=False
        self.cleanup_errors=[]
    def __getattr__(self,name):return getattr(self.native,name)
    def key(self,phase,inputs,window):
        require(phase in ('forward','vjp') and len(inputs)==(3 if phase=='forward' else 4),'Exact phase arity')
        self.native.validate(*inputs,window=window)
        require(self.native.flags()==[True,False,False,False,False],'Original strict arithmetic flags')
        require(not self.torch.is_autocast_enabled('cuda'),'Operation screen uses original explicit dtypes with autocast off')
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8','Original pre-CUDA cuBLAS workspace contract')
        metadata=[]
        for value in inputs:
            shape,stride=tuple(value.shape),tuple(value.stride())
            require(all(n>0 for n in shape) and all(s>0 for s in stride),'Positive captured operand layout')
            extent=1+sum((n-1)*s for n,s in zip(shape,stride))
            require(extent<=2*value.numel(),'Bounded static strided allocation')
            metadata.append((shape,stride,str(value.dtype),str(value.device)))
        return (phase,window,tuple(metadata))
    def prepare(self,phase,inputs,window):
        """Two warmups and one capture, all excluded from productive ledgers."""
        require(not self.closed and not self.busy and not self.failed,'Open serial graph preparation')
        key=self.key(phase,inputs,window)
        require(key not in self.entries and len(self.entries)<GRAPH_CAP,'Explicit bounded graph keys; no implicit capture/eviction')
        torch=self.torch;caller=torch.cuda.current_stream(inputs[0].device)
        side=torch.cuda.Stream(device=inputs[0].device)
        incoming_fill=bool(torch.utils.deterministic.fill_uninitialized_memory)
        before=snapshot(self.native);graph=None;began=time.perf_counter();self.busy=True
        try:
            static=tuple(torch.empty_strided(tuple(x.shape),tuple(x.stride()),dtype=x.dtype,device=x.device) for x in inputs)
            for target,source in zip(static,inputs):target.copy_(source)
            side.wait_stream(caller)
            call=getattr(self.native,phase)
            with torch.cuda.stream(side):
                for _ in range(2):
                    warm=call(*static,window);del warm
            side.synchronize()  # Preparation only; never inside capture or replay.
            restore(self.native,before)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=side,capture_error_mode='global'):
                captured=call(*static,window)
            outputs=(captured,) if phase=='forward' else tuple(captured)
            delta=difference(before,snapshot(self.native))
            require(delta['fill_ledger']==dict(entries=1,completed=1,restored=1,incoming=[incoming_fill],secondary_errors=[]),'One complete original fill lifecycle captured')
            require(delta['ledger']['analytic_one_key_rows']==(0 if phase=='forward' else 32),'Original query0 one-valid-key guard executed during capture')
            caller.wait_stream(side)
            require(torch.cuda.memory_allocated(inputs[0].device)<=GPU_BYTES_CAP,'Bounded two-graph allocator footprint')
            self.entries[key]=dict(graph=graph,inputs=static,outputs=outputs,delta=delta,
                caller=caller,caller_id=caller.cuda_stream,device=inputs[0].device)
            self.preparation.append(dict(phase=phase,window=window,key=repr(key),native_warmups=2,
                captured_native_calls=1,seconds=time.perf_counter()-began,productive_ledger_delta=delta,
                static_input_bytes=sum(x.numel()*x.element_size() for x in static),
                graph_output_bytes=sum(x.numel()*x.element_size() for x in outputs),
                allocated_bytes=torch.cuda.memory_allocated(inputs[0].device),
                reserved_bytes=torch.cuda.memory_reserved(inputs[0].device)))
        except BaseException:
            self.failed=True
            for action in (side.synchronize,None if graph is None else graph.reset):
                if action is not None:
                    try:action()
                    except BaseException as error:self.cleanup_errors.append(repr(error))
            raise
        finally:
            restore(self.native,before);self.busy=False
        require(snapshot(self.native)==before,'Preparation never doubles original ledgers')
        return self.preparation[-1]
    def invoke(self,phase,inputs,window):
        require(not self.closed and not self.busy and not self.failed,'One serial productive graph invocation')
        key=self.key(phase,inputs,window)
        require(key in self.entries,'Prepare exact phase/shape/strides/window before timing')
        entry=self.entries[key];torch=self.torch
        require(torch.cuda.current_stream(entry['device']).cuda_stream==entry['caller_id'],'Same caller stream orders static copy, graph, clone and next overwrite')
        self.busy=True
        try:
            for target,source in zip(entry['inputs'],inputs):target.copy_(source)
            entry['graph'].replay()
            # Graph-private outputs never escape. Each result owns independent
            # storage through any later graph replay or live autograd context.
            outputs=tuple(value.clone(memory_format=torch.preserve_format) for value in entry['outputs'])
            require(all(a.data_ptr()!=b.data_ptr() for a,b in zip(outputs,entry['outputs'])),'Private graph outputs never alias public results')
            advance(self.native,entry['delta'],bool(torch.utils.deterministic.fill_uninitialized_memory))
            return outputs[0] if phase=='forward' else outputs
        except BaseException:
            self.failed=True;raise
        finally:self.busy=False
    def forward(self,q,k,v,window):return self.invoke('forward',(q,k,v),window)
    def vjp(self,q,k,v,go,window):return self.invoke('vjp',(q,k,v,go),window)
    def close(self):
        require(not self.busy and not self.closed,'One quiescent graph cleanup')
        # Caller-owned output clones survive reset; pool/static buffers are private.
        for entry in self.entries.values():entry['caller'].synchronize()
        for entry in self.entries.values():entry['graph'].reset()
        self.entries.clear();self.closed=True

def create(torch,*,enabled=False):
    if not enabled:raise RuntimeError('Graph schedule requires separate root operation admission')
    raw=PROVIDER.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PROVIDER_SHA,'Exact current fused-pack provider')
    spec=importlib.util.spec_from_file_location('graph_exact_current_GF',PROVIDER)
    provider=importlib.util.module_from_spec(spec);spec.loader.exec_module(provider)
    return Schedule(torch,provider.create(torch,enabled=True))
