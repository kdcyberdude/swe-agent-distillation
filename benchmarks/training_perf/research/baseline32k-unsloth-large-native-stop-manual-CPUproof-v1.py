"""Independent CPU-only checks of actual stop edits and strict saved-tensor guard."""
import ast, hashlib, json, os, subprocess, sys, types
from pathlib import Path
worker=__import__('baseline32k-unsloth-large-GRPO32K-sharded-worker-v4')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
assert os.sched_getaffinity(0)=={43}
checks=[]
def check(name,value):
    assert value,name
    checks.append(dict(check=name,passed=True))
def pin(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
path=ROOT/'benchmarks/results/training_perf/baseline32k-unsloth-large-GRPO32K-sharded-v5/work/unsloth_compiled_cache/UnslothGRPOTrainer.py'
text=path.read_text();assert hashlib.sha256(text.encode()).hexdigest()==worker.NATIVE_METHOD_SOURCE_SHA
methods,receipts,originals=worker.native_method_sources(text)
check('actual generated methods have only declared four exact source edits',len(methods)==3 and sum(len(x['edits']) for x in receipts)==4 and all(x['inverse_exact'] for x in receipts))
self=types.SimpleNamespace(_native_stop_ids=(1,106,50),eos_token_id=1,pad_token_id=0)
first=next(x for x in methods if x.name=='_generate_single_turn')
predicate=next(x for x in ast.walk(first) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='is_eos' for t in x.targets))
expr=compile(ast.Expression(predicate.value),'<actual private native-stop predicate>','eval')
for token in range(112):assert bool(eval(expr,dict(completion_ids=token,self=self)))==(token in {1,106,50})
check('actual private predicate membership exhaustive token0 through111',True)
for name in ['_generate','_generate_and_score_completions']:
    method=next(x for x in methods if x.name==name)
    node=next(x for x in ast.walk(method) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='eos_and_pad' for t in x.targets))
    allowed=eval(compile(ast.Expression(node.value),'<actual native-stop truncation membership>','eval'),dict(self=self))
    check(name+' exact nativeSTOP plus PAD membership',allowed==[1,106,50,0])
# Derive integer first-stop behavior from the actual predicate; preserve the
# original inclusive crop suffix, whose source inverse is exact above.
cases=[([211,106,0,0],[211,106],False),([212,50,0,0],[212,50],False),([213,1,0,0],[213,1],False),([214,215],[214,215],True),([50,106,1,0],[50],False)]
for tokens,expected,truncated in cases:
    first=next((i for i,t in enumerate(tokens) if eval(expr,dict(completion_ids=t,self=self))),len(tokens))
    cropped=tokens[:first+1]
    assert cropped==expected and (cropped[-1] not in {1,106,50,0})==truncated
check('native1/106/50 earlieststop inclusive unequalPAD and no-stop cases',True)
check('actual cloned generate passes explicit nativePAD0',any(isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='generate' and any(k.arg=='pad_token_id' and isinstance(k.value,ast.Attribute) and k.value.attr=='pad_token_id' for k in x.keywords) for x in ast.walk(methods[0])))
class Tensor:
    def __init__(self,device,count,floating):
        self.device=types.SimpleNamespace(type=device);self.count=count;self.floating=floating;self.shape=(count,);self.dtype='float32' if floating else 'int64';self.requires_grad=False;self.layout='strided';self.detaches=0
    def numel(self):return self.count
    def is_floating_point(self):return self.floating
    def stride(self):return (1,)
    def element_size(self):return 4 if self.floating else 8
    def detach(self):self.detaches+=1;return self
hooks={}
def saved_hooks(pack,unpack):hooks.update(pack=pack,unpack=unpack);return hooks
fake=types.SimpleNamespace(autograd=types.SimpleNamespace(graph=types.SimpleNamespace(saved_tensors_hooks=saved_hooks)))
result={'saved_tensor_devices':{}};worker.activation_guard(fake,result)
value=Tensor('cpu',1,True)
try:hooks['pack'](value)
except AssertionError:pass
else:raise AssertionError('CPU scalar floating activation admitted')
check('nonempty CPU scalarfloat remains rejected before detach',value.detaches==0 and result['rejected_saved_tensor_metadata']['numel']==1 and result['rejected_saved_tensor_metadata']['nbytes']==4)
first_metadata=result['rejected_saved_tensor_metadata'].copy()
value=Tensor('cpu',5,True)
try:hooks['pack'](value)
except AssertionError:pass
else:raise AssertionError('CPU vector floating activation admitted')
check('CPU vector remains rejected and first metadata unchanged',result['rejected_saved_tensor_metadata']==first_metadata and value.detaches==0)
for device,count,floating in [('cuda',5,True),('cpu',0,True),('cpu',1,False)]:
    value=Tensor(device,count,floating);assert hooks['pack'](value) is value and value.detaches==1
check('original CUDAfloat/empty/integer saved tensors allowed unchanged',True)
s=Path(worker.__file__).read_text()
check('instance methods retain original class cell and wrapper code/globals',all(x in s for x in ["fn=rebuild(original,getattr(private,name).__code__,original.__closure__)","fn=rebuild(outer,outer.__code__,(cell,))","FunctionType(code,original.__globals__","signature(original.__code__)==signature("]))
check('scalar tokenizer/trainerEOS1 and nativePAD0 enforce exact pinned cohort',all(x in s for x in ['stops==(1,106,50)',"config['pad_token_id']==0",'trainer.eos_token_id==1 and trainer.pad_token_id==0','trainer.mask_truncated_completions is True']))
prior=(HERE/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v3.py').read_text()
oldtree=ast.parse(prior);newtree=ast.parse(s)
newtree.body=[x for x in newtree.body if not (isinstance(x,ast.FunctionDef) and x.name in ('native_method_sources','bind_native_stops')) and not (isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('NATIVE_METHOD_SOURCE_SHA','NATIVE_WRAPPER_SOURCE_SHA') for t in x.targets))]
for i,node in enumerate(newtree.body):
    if isinstance(node,ast.FunctionDef) and node.name=='activation_guard':newtree.body[i]=next(x for x in oldtree.body if isinstance(x,ast.FunctionDef) and x.name=='activation_guard')
    if isinstance(node,ast.FunctionDef) and node.name=='run':
        source=ast.get_source_segment(s,node)
        for after,before in [
            ('BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED','BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED'),
            ('baseline32k_unsloth_large_GRPO32K_sharded_actual_v4','baseline32k_unsloth_large_GRPO32K_sharded_actual_v3'),
            ('        bind_native_stops(trainer,result)\n',''),
            ("                if name=='generate':\n                    gc=k.get('generation_config',getattr(obj,'generation_config',None))\n                    row.update(requested_EOS=getattr(gc,'eos_token_id',None),requested_PAD_config=getattr(gc,'pad_token_id',None),requested_PAD_kwarg=k.get('pad_token_id'),witness_scope='Entered-call config/kwargs only; no sampling/cache/device-timestamp assertion.')\n",'')]:
            assert source.count(after)==1;source=source.replace(after,before,1)
        newtree.body[i]=ast.parse(source).body[0]
check('whole worker AST inverse apart from named stop/binding/metadata/schema/flag edits',ast.dump(newtree,include_attributes=False)==ast.dump(oldtree,include_attributes=False))
p=subprocess.run([sys.executable,'-B',worker.__file__],capture_output=True,text=True,timeout=10)
check('actual default-off worker zeroGPU',p.returncode==0 and json.loads(p.stdout)['frameworks_GPU_Docker_calls']==0 and not p.stderr)
print(json.dumps(dict(passed=True,worker=pin(Path(worker.__file__)),generated_source=pin(path),checks=checks,scope='Actual source transform/predicate/truncation expressions and guard executed on CPU scalar facades. Clone/super/wrapper routes independently inspected; real Torch tensors/GPU/generated-instance binding remain held.',resources=dict(CPU=43,RAM_limit_MiB=2048,framework_imports=0,GPU_Docker_AP_queue_actions=0,tensor_payload_reads=0)),indent=2))
