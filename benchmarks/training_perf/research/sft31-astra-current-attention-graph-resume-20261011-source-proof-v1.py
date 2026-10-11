"""Framework-free source and ownership/ledger simulation; not CUDA qualification."""
import ast
from copy import deepcopy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
P='sft31-astra-current-attention-graph-resume-20261011-'
def load(path):
    spec=importlib.util.spec_from_file_location('graph_source_proof',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def strides(shape):
    result=[];n=1
    for value in reversed(shape):result.append(n);n*=value
    return tuple(reversed(result))
class Tensor:
    def __init__(self,shape,stride=None,value=0):
        self.shape=shape;self._stride=stride or strides(shape);self.value=value;self.dtype='BF16';self.device='cuda:0'
    def stride(self):return self._stride
    def numel(self):return math.prod(self.shape)
    def element_size(self):return 2
    def copy_(self,other):self.value=other.value;return self
    def clone(self,**kwargs):return Tensor(self.shape,self._stride,self.value)
    def data_ptr(self):return id(self)
class Stream:
    next_id=0
    def __init__(self,device=None):Stream.next_id+=1;self.cuda_stream=Stream.next_id
    def wait_stream(self,other):pass
    def synchronize(self):pass
class Graph:
    def replay(self):self.callback()
    def reset(self):self.callback=None
class Context:
    def __init__(self,cuda,stream,graph=None):self.cuda,self.stream,self.graph=cuda,stream,graph
    def __enter__(self):
        self.old=self.cuda.current;self.cuda.current=self.stream;self.cuda.capturing=self.graph
    def __exit__(self,*args):self.cuda.current=self.old;self.cuda.capturing=None
class CUDA:
    Stream=Stream;CUDAGraph=Graph
    def __init__(self):self.current=Stream();self.capturing=None
    def current_stream(self,device=None):return self.current
    def stream(self,stream):return Context(self,stream)
    def graph(self,graph,stream,capture_error_mode):return Context(self,stream,graph)
    def memory_allocated(self,device=None):return 1024
    def memory_reserved(self,device=None):return 2048

def fake_core(torch,fail_capture=False):
    core=SimpleNamespace(ledger={'forward_mm':0,'backward_mm':0,'analytic_one_key_rows':0},
        packing_ledger={'calls':0},fused_ledger={'launches':0},
        fill_ledger=dict(entries=0,completed=0,restored=0,incoming=[],secondary_errors=[]),
        flags=lambda:[True,False,False,False,False],validate=lambda *args,**kwargs:None)
    def call(phase,inputs,window):
        core.ledger['forward_mm' if phase=='forward' else 'backward_mm']+=1
        core.ledger['analytic_one_key_rows']+=0 if phase=='forward' else 32
        core.packing_ledger['calls']+=1;core.fused_ledger['launches']+=int(phase=='vjp')
        for key in ('entries','completed','restored'):core.fill_ledger[key]+=1
        core.fill_ledger['incoming'].append(True)
        if fail_capture and torch.cuda.capturing is not None:raise ValueError('injected capture failure')
        out=(Tensor((1,1627,32,256)),) if phase=='forward' else tuple(Tensor(x.shape) for x in inputs[:3])
        def calculate():
            for i,value in enumerate(out):value.value=sum(x.value for x in inputs)+i
        calculate()
        if torch.cuda.capturing is not None:torch.cuda.capturing.callback=calculate
        return out[0] if phase=='forward' else out
    core.forward=lambda q,k,v,window:call('forward',(q,k,v),window)
    core.vjp=lambda q,k,v,go,window:call('vjp',(q,k,v,go),window)
    return core

def prove():
    m=load(HERE/(P+'candidate-v1.py'));op=load(HERE/(P+'operation-v1.py'))
    original=load(m.PROVIDER);rendered=original.render()
    assert original.inverse(rendered)==original._source('base')
    assert hashlib.sha256(m.PROVIDER.read_bytes()).hexdigest()==m.PROVIDER_SHA
    assert op._inverse==op._admission
    tree=ast.parse(rendered)
    calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
    assert not ({'item','synchronize'}&calls)
    candidate=ast.parse((HERE/(P+'candidate-v1.py')).read_text())
    invoke=next(n for n in ast.walk(candidate) if isinstance(n,ast.FunctionDef) and n.name=='invoke')
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ('item','synchronize') for n in ast.walk(invoke))
    fake=SimpleNamespace(cuda=CUDA(),utils=SimpleNamespace(deterministic=SimpleNamespace(fill_uninitialized_memory=True)),
        preserve_format='preserve',is_autocast_enabled=lambda device:False,
        empty_strided=lambda shape,stride,**kw:Tensor(shape,stride))
    old=os.environ.get('CUBLAS_WORKSPACE_CONFIG');os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    try:
        core=fake_core(fake);schedule=m.Schedule(fake,core);initial=m.snapshot(core)
        raw_values=(Tensor((1,32,1627,256),value=1),Tensor((1,16,1627,256),value=2),Tensor((1,16,1627,256),value=3),Tensor((1,1627,32,256),value=4))
        original_strides=((13328384,256,8192,1),(6664192,256,4096,1),(6664192,256,4096,1),(13328384,8192,256,1))
        descriptors={'tensors':[dict(name='layer0.'+name,shape=list(value.shape),stride=list(stride))
            for name,value,stride in zip(('Q','K','V','gO'),raw_values,original_strides)]}
        fixture={'layer0.'+name:value for name,value in zip(('Q','K','V','gO'),raw_values)}
        values=op.fixture_inputs(fake,fixture,descriptors,0)
        assert tuple(v.stride() for v in values)==original_strides and tuple(v.value for v in values)==(1,2,3,4)
        try:schedule.forward(*values[:3],1024)
        except ValueError:pass
        else:raise AssertionError('Unprepared replay allowed')
        schedule.prepare('forward',values[:3],1024);schedule.prepare('vjp',values,1024)
        assert m.snapshot(core)==initial
        first=schedule.forward(*values[:3],1024);first_value=first.value
        gradients=schedule.vjp(*values,1024)
        for value in values:value.value+=10
        second=schedule.forward(*values[:3],1024)
        assert first.value==first_value and second.value==first_value+30 and first.data_ptr()!=second.data_ptr()
        assert core.ledger==dict(forward_mm=2,backward_mm=1,analytic_one_key_rows=32)
        assert core.fill_ledger==dict(entries=3,completed=3,restored=3,incoming=[True]*3,secondary_errors=[])
        caller=fake.cuda.current;fake.cuda.current=Stream()
        try:schedule.forward(*values[:3],1024)
        except ValueError:pass
        else:raise AssertionError('Cross-stream overwrite allowed')
        fake.cuda.current=caller;schedule.close();assert first.value==first_value
        bad_core=fake_core(fake,True);bad=m.Schedule(fake,bad_core);before=m.snapshot(bad_core)
        try:bad.prepare('forward',values[:3],1024)
        except ValueError as error:assert str(error)=='injected capture failure'
        else:raise AssertionError('Injected capture failure lost')
        assert m.snapshot(bad_core)==before and bad.failed and not bad.entries
        bad.close()
    finally:
        if old is None:os.environ.pop('CUBLAS_WORKSPACE_CONFIG',None)
        else:os.environ['CUBLAS_WORKSPACE_CONFIG']=old
    assert 'torch' not in sys.modules
    for suffix in ('candidate-v1.py','operation-v1.py','assemble-v1.py','prepare-v1.py','source-proof-v1.py'):
        ast.parse((HERE/(P+suffix)).read_text())
    return dict(passed=True,framework_imports=0,GPU_calls=0,payload_bytes_read=0,
        current_provider_SHA=m.PROVIDER_SHA,whole_current_math_source_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
        whole_current_core_inverse=True,current_math_statements_changed=0,whole_inherited_admission_inverse=True,
        current_math_has_no_item_or_synchronize=True,replay_has_no_item_or_synchronize=True,
        simulated_preparation_preserves_ledgers=True,simulated_replay_advances_once=True,
        simulated_changed_input_copy=True,simulated_original_strided_fixture_restoration=True,simulated_live_output_ownership_and_close=True,
        simulated_unprepared_and_cross_stream_rejections=True,simulated_capture_failure_preserves_counters=True,
        actual_CUDA_capture_qualified=False,actual_numerical_qualified=False,actual_performance_qualified=False)
if __name__=='__main__':print(json.dumps(prove(),indent=2))
