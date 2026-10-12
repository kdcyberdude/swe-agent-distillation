"""Stdlib actual observer-source fixtures; no model/GPU/framework import."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import types

HERE=Path(__file__).resolve().parent
P=HERE/'baseline32k-large-native-placement-observer-candidate-v1.py'
F=HERE/'rl32k_baseline_audit_20261012';sys.path.insert(0,str(F))
spec=importlib.util.spec_from_file_location('observer_private_source_CPU',P);candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)
native=candidate.original();source,control,changes=native.render_worker();modified,delta=candidate.transform(source)
assert len(delta)==3
oldtree=ast.parse(source);newtree=ast.parse(modified)
oldfunc={x.name:ast.dump(x,include_attributes=False) for x in oldtree.body if isinstance(x,ast.FunctionDef)}
newfunc={x.name:ast.dump(x,include_attributes=False) for x in newtree.body if isinstance(x,ast.FunctionDef)}
assert oldfunc.keys()==newfunc.keys()
assert [x for x in oldfunc if oldfunc[x]!=newfunc[x]]==['placement_audit']
fn=next(x for x in newtree.body if isinstance(x,ast.FunctionDef) and x.name=='placement_audit')
ns={'UUIDS':['GPU-test'+str(i) for i in range(6)]}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual scoped observer fixture>','exec'),ns)
checks=['allfunctions exceptobserver ASTidentical','full sourceinverse exact']
class Device:
    def __init__(self,kind,index=None):self.type=kind;self.index=index
    def __str__(self):return self.type if self.index is None else self.type+':'+str(self.index)
    def __eq__(self,other):return isinstance(other,Device) and (self.type,self.index)==(other.type,other.index)
class Tensor:
    def __init__(self,index=None,kind='cuda',n=16,floating=True):
        self.device=Device(kind,index);self.shape=(n,);self.dtype='torch.float32' if floating else 'torch.int64';self.requires_grad=False;self.n=n;self.floating=floating
    def numel(self):return self.n
    def element_size(self):return 4
    def data_ptr(self):return 100
    def is_floating_point(self):return self.floating
class Model:
    def __init__(self,ids,mapping='default'):
        self.parameters=[('layer'+str(i)+'.weight',Tensor(i)) for i in ids]
        self.hf_device_map={str(i):i for i in ids} if mapping=='default' else mapping
        self.buffers=[];self.embedding=Tensor(0)
    def named_parameters(self,remove_duplicate=False):return self.parameters
    def named_buffers(self,remove_duplicate=False):return self.buffers
    def get_input_embeddings(self):return types.SimpleNamespace(weight=self.embedding)
    def get_output_embeddings(self):return types.SimpleNamespace(weight=self.embedding)
def audit(model,opt=None):
    result={'placement_audits':[]};ns['placement_audit'](model,opt,result,'fixture');return result['placement_audits'][-1]
def reject(name,model,opt=None):
    result={'placement_audits':[]}
    try:ns['placement_audit'](model,opt,result,'negative')
    except AssertionError:
        assert result['placement_audits'];checks.append(name)
    else:raise AssertionError(name)
row=audit(Model(range(5)));assert row['used_parameter_CUDA_indices']==list(range(5)) and row['unused_parameter_CUDA_indices']==[5] and row['all_admitted_cards_have_parameters'] is False
checks.append('actual retained0..4map acceptedand5unused recorded')
row=audit(Model([0,5]));assert row['used_parameter_CUDA_indices']==[0,5];checks.append('noncontiguous admitted multiGPU accepted')
assert audit(Model(range(6)))['all_admitted_cards_have_parameters'];checks.append('all6mapping stillvalid')
assert audit(Model([0,1],None))['actual_hf_device_map_present'] is False;checks.append('missingmap usesauthoritativeCUDAparameterinventory')
reject('singleGPU rejected',Model([0]));reject('outsideadmittedGPU rejected',Model([0,6]));reject('mismatchedmap rejected',Model([0,1],{'x':0,'y':2}));reject('CPUmap rejected',Model([0,1],{'x':'cpu'}))
m=Model([0,1]);m.parameters[0]=('CPUweight',Tensor(kind='cpu'));reject('CPUweight rejected unchanged',m)
m=Model([0,1]);m.buffers=[('saved_activation',Tensor(kind='cpu'))];reject('CPUfloatingbuffer rejected unchanged',m)
m=Model([0,1]);m.buffers=[('rotary.inv_freq',Tensor(kind='cpu',n=4)),('q.weight_shape',Tensor(kind='cpu',n=2,floating=False))];audit(m);checks.append('onlyexisting sourcebacked CPUmetadata exceptions retained')
m=Model([0,1]);param=m.parameters[0][1];opt=types.SimpleNamespace(state={param:{'moment':Tensor(0),'step':Tensor(kind='cpu',n=1)}});audit(m,opt);checks.append('matchingCUDAoptimizer andCPUstep acceptedunchanged')
reject('CPUoptimizerpayload rejected unchanged',m,types.SimpleNamespace(state={param:{'moment':Tensor(kind='cpu')}}))
reject('wrongCUDAoptimizerdevice rejected unchanged',m,types.SimpleNamespace(state={param:{'moment':Tensor(1)}}))
original_globals=native.worker.__globals__
# Exercise actual worker code only withrenderreturning inert run(); no mathematical
# nativeworker isexecuted. Thisproves privateglobals handoff without global edits.
inert="def run():\n    return 'private-observer-CPU-fixture'\n"
previous=candidate.render_worker
candidate.render_worker=lambda control=None:(inert,control,[])
original_env=native.os.environ.copy();native.os.environ['RL32K_MEASUREMENT_MODE']='pilot';native.os.environ['CUDA_VISIBLE_DEVICES']=','.join(native.base.ALL_UUIDS)
try:assert candidate.worker()=='private-observer-CPU-fixture'
finally:candidate.render_worker=previous;native.os.environ.clear();native.os.environ.update(original_env)
assert original_globals['render_worker'] is native.render_worker;checks.append('private originalworker code/globals preserved; no foreignmodule rebinding')
plain=subprocess.run([sys.executable,'-B',str(P)],capture_output=True,text=True,timeout=5)
assert plain.returncode==0 and json.loads(plain.stdout)==dict(default_off=True,GPU_framework_Docker_calls=0);checks.append('defaultoff noframework_GPU_Docker')
def pin(p):
 raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
report=dict(schema='baseline32k_large_native_placement_observer_CPUproof_v1',passed=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,candidate=pin(P),CPUproof_source=pin(Path(__file__)),native_wrapper=pin(candidate.FOREIGN),control=pin(control),original_rendered_source_sha256=hashlib.sha256(source.encode()).hexdigest(),candidate_rendered_source_sha256=hashlib.sha256(modified.encode()).hexdigest(),source_inverse_exact=True,changed_function_names=['placement_audit'],math_other_functions_AST_identical=True,framework_GPU_Docker_queue_calls=0,qualification='Observer source/control fixtures only. Actualmodel load/fit/learning/quality/performance unknown.')
out=HERE/'baseline32k-large-native-placement-observer-CPUproof-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
