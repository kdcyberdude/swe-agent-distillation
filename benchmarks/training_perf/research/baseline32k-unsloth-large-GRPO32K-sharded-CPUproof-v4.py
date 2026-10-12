"""Actual private method/closure integer semantics on CPU facades, never GPU qualification."""
import ast
import copy
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace,FunctionType
from typing import Any

H=Path(__file__).resolve().parent;ROOT=H.parents[2];B=ROOT/'benchmarks/results/training_perf'
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v4.py'
OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v3.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v4.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v4.json'
AUDIT=H/'baseline32k-unsloth-large-EOS-source-audit-v1.json'
SOURCE=B/'baseline32k-unsloth-large-GRPO32K-sharded-v5/work/unsloth_compiled_cache/UnslothGRPOTrainer.py'
WRAPPER=B/'unsloth103-RL-wrapper-source-v1/rl.py'


def ref(p):
    assert p.stat().st_size<=2**20
    r=p.read_bytes();return dict(path=str(p),bytes=len(r),sha256=hashlib.sha256(r).hexdigest())


def function(text,name):
    return next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)


def segment(text,name):return ast.get_source_segment(text,function(text,name))


class Tensor:
    dtype='CPU_facade_int64';device='cuda:0'
    def __init__(self,values):self.values=copy.deepcopy(values)
    def size(self,dim):return len(self.values) if dim==0 else len(self.values[0])
    def __iter__(self):return iter(Tensor(row) for row in self.values)
    def __getitem__(self,key):
        if isinstance(key,tuple):return Tensor([row[key[1]] for row in self.values[key[0]]])
        if isinstance(key,Tensor):return Tensor([v for v,m in zip(self.values,key.values) if m])
        return Tensor(self.values[key]) if isinstance(key,slice) else self.values[key]
    def __setitem__(self,key,value):
        it=iter(value.values)
        for i,m in enumerate(key.values):
            if m:self.values[i]=next(it)
    def __eq__(self,other):return Tensor([[x==other for x in row] for row in self.values])
    def __or__(self,other):return Tensor([[a or b for a,b in zip(x,y)] for x,y in zip(self.values,other.values)])
    def any(self,dim):return Tensor([any(row) for row in self.values])
    def argmax(self,dim):return Tensor([next((i for i,x in enumerate(row) if x),0) for row in self.values])
    def int(self):return self
    def bool(self):return self
    def unsqueeze(self,dim):return Tensor([[v] for v in self.values])
    def expand(self,n,_):return Tensor([list(self.values) for i in range(n)])
    def __le__(self,other):return Tensor([[v<=y[0] for v in row] for row,y in zip(self.values,other.values)])
    def __invert__(self):return Tensor([not v for v in self.values])
    def __mul__(self,other):return Tensor([[v*int(y[0]) for v in row] for row,y in zip(self.values,other.values)])
    def tolist(self):return list(self.values)


def main():
    began=time.monotonic();assert not PROOF.exists() and not PREP.exists()
    spec=importlib.util.spec_from_file_location('_native_stop_source_only',WORKER)
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    old=OLD.read_text();new=WORKER.read_text();assert ref(OLD)['sha256']=='11bc4982ccaa2f3fccdb857636c533c41c98228dcce10e93a37108a9664bf322'
    # Whole-worker inverse retains attention/loss/rewards/optimizer/allocation source.
    restored=new
    first=restored.index('NATIVE_METHOD_SOURCE_SHA=');last=restored.index('EXPECTED_VERSIONS=',first)
    restored=restored[:first]+restored[last:]
    restored=restored.replace(segment(restored,'activation_guard'),segment(old,'activation_guard'))
    restored=restored.replace('BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED','BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED')
    restored=restored.replace('baseline32k_unsloth_large_GRPO32K_sharded_actual_v4','baseline32k_unsloth_large_GRPO32K_sharded_actual_v3')
    restored=restored.replace('        bind_native_stops(trainer,result)\n','')
    entered="\n                if name=='generate':\n                    gc=k.get('generation_config',getattr(obj,'generation_config',None))\n                    row.update(requested_EOS=getattr(gc,'eos_token_id',None),requested_PAD_config=getattr(gc,'pad_token_id',None),requested_PAD_kwarg=k.get('pad_token_id'),witness_scope='Entered-call config/kwargs only; no sampling/cache/device-timestamp assertion.')"
    assert restored.count(entered)==1;restored=restored.replace(entered,'');assert restored==old
    text=SOURCE.read_text();assert ref(SOURCE)['sha256']==worker.NATIVE_METHOD_SOURCE_SHA
    assert ref(WRAPPER)['sha256']==worker.NATIVE_WRAPPER_SOURCE_SHA
    changed,edits,originals=worker.native_method_sources(text)
    torch=SimpleNamespace(Tensor=Tensor,long='CPU_facade_long',no_grad=nullcontext,
        full=lambda shape,value,**kw:Tensor([value]*shape[0]),arange=lambda n,**kw:Tensor(list(range(n))),
        tensor=lambda values,**kw:Tensor(values))
    class Base:
        def _prepare_inputs(self,value):self.base_preparation_calls+=1;return value
    def unwrap(model,*args,**kw):return nullcontext(model)
    ns=dict(__name__='_CPU_semantic_facades',torch=torch,Any=Any,Base=Base,
        is_conversational=lambda value:True,profiling_context=lambda *a,**k:nullcontext(),
        unwrap_model_for_generation=unwrap,FSDP=SimpleNamespace(),nullcontext=nullcontext)
    cls=ast.ClassDef(name='_UnslothGRPOTrainer',bases=[ast.Name(id='Base',ctx=ast.Load())],keywords=[],body=copy.deepcopy(originals),decorator_list=[])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(SOURCE),'exec'),ns)
    core=ns['_UnslothGRPOTrainer'];original_class_methods={name:getattr(core,name) for name in ('_generate_single_turn','_generate','_generate_and_score_completions')}
    wrapper_node=function(WRAPPER.read_text(),'_wrap_grpo_generate_and_score')
    wn={};exec(compile(ast.Module(body=[wrapper_node],type_ignores=[]),str(WRAPPER),'exec'),wn)
    wn['_wrap_grpo_generate_and_score'](core);original_outer=core._generate_and_score_completions
    def trainer():
        obj=core();obj.eos_token_id=1;obj.pad_token_id=0;obj.mask_truncated_completions=True
        obj.use_vllm=False;obj.use_transformers_paged=False;obj.tools=None;obj.chat_template=None;obj.chat_template_kwargs={}
        obj.accelerator=SimpleNamespace(device='cuda:0');obj.is_fsdp_enabled=False
        obj.args=SimpleNamespace(ds3_gather_for_generation=False);obj.base_preparation_calls=0
        obj.generation_config=SimpleNamespace(eos_token_id=1,pad_token_id=0,temperature=1.,max_new_tokens=32699)
        obj.generation_kwargs={};obj.processing_class=SimpleNamespace(eos_token_id=1,pad_token_id=0)
        return obj
    previous_path=worker.Path
    native=B/'unsloth-large-QAT-model-metadata-v2/generation_config.json'
    worker.Path=lambda value:native if str(value)=='/native-model/generation_config.json' else Path(value)
    cases=[]
    fixtures=[
        ('native1',[[201,1,0,0],[202,203,1,0]]),
        ('native106',[[201,106,0,0],[202,203,106,0]]),
        ('native50',[[201,50,0,0],[202,203,50,0]]),
        ('multipleStops',[[201,106,50,1],[202,50,106,1]]),
        ('unequalStopsPadding',[[106,0,0,0],[201,202,203,50]]),
        ('noStopTruncated',[[201,202,203,204],[205,206,207,208]]),
        ('padOnlyOriginalSemantics',[[0,0,0,0],[201,202,203,0]]),
    ]
    try:
        for label,raw in fixtures:
            obj=trainer();prefix=[[0,111,112],[113,114,115]];mask=[[0,1,1],[1,1,1]]
            obj.processing_class.apply_chat_template=lambda **kw:dict(input_ids=Tensor(prefix),attention_mask=Tensor(mask))
            requested=[]
            def generate(**kwargs):
                assert kwargs['pad_token_id']==0 and kwargs['generation_config'].eos_token_id==[1,106,50]
                requested.append(dict(EOS=kwargs['generation_config'].eos_token_id,PAD=kwargs['pad_token_id']))
                return Tensor([p+r for p,r in zip(prefix,raw)])
            obj.model=SimpleNamespace(training=True,generate=generate);obj.model_wrapped=obj.model
            evidence={};status=worker.bind_native_stops(obj,evidence)
            prompt_ids,ids,logps,extra=obj._generate_single_turn([[],[]])
            expected=[]
            for row in raw:
                end=next((i for i,x in enumerate(row) if x in (1,106,50)),None)
                expected.append(row[:end+1] if end is not None else row)
            assert ids==expected and prompt_ids==[[111,112],[113,114,115]] and logps is None and extra=={}
            assert obj.base_preparation_calls==1 and obj.eos_token_id==1 and obj.processing_class.eos_token_id==1
            assert obj.generation_config.temperature==1. and obj.generation_config.max_new_tokens==32699
            assert obj.generation_kwargs==dict(eos_token_id=[1,106,50],pad_token_id=0)
            assert obj._generate_single_turn.__func__ is not core._generate_single_turn
            # Both exact patched membership sites and the actual score-mask multiplication.
            truncations=[];masked=None
            for method,input_name in [('_generate','completion_ids'),('_generate_and_score_completions','completion_ids_list')]:
                fn=next(n for n in changed if n.name==method)
                if method=='_generate':
                    site=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='eos_and_pad' for t in n.targets));nodes=fn.body[site:site+2]
                else:nodes=next(n.body for n in fn.body if isinstance(n,ast.If) and ast.unparse(n.test)=='self.mask_truncated_completions')
                env=dict(self=obj,device='cuda:0',torch=torch,completion_mask=Tensor([[1]*len(row) for row in ids]),tool_mask=None)
                env[input_name]=ids;exec(compile(ast.fix_missing_locations(ast.Module(body=copy.deepcopy(nodes),type_ignores=[])),str(SOURCE)+':actual masks','exec'),env)
                want=[row[-1] not in (1,106,50,0) for row in ids]
                assert env['is_truncated'].values==want;truncations.append(want)
                if method!='_generate':masked=env['completion_mask'].values;assert masked==[[0 if bad else 1]*len(row) for row,bad in zip(ids,want)]
            assert truncations[0]==truncations[1]
            assert status['calls'][0]['status']=='returned'
            cases.append(dict(case=label,input_rows=raw,actual_cropped_rows=ids,both_truncation_sites=truncations[0],actual_completion_mask=masked,
                direct_generate_kwargs=requested,base_super_preparation_calls=1,postcrop_native_stop_metadata=status['calls'][0]['rows']))
            # Original core class and restore wrapper stay untouched; private wrapper code/globals/cell semantics preserved.
            outer=obj._generate_and_score_completions.__func__
            assert outer.__code__ is original_outer.__code__ and outer.__globals__ is original_outer.__globals__
            assert outer.__closure__[0] is not original_outer.__closure__[0]
            assert outer.__closure__[0].cell_contents.__closure__[0].cell_contents is core
        rejected=[]
        for label,field,value in [('wrong_scalarEOS','eos_token_id',[1,106,50]),('wrongPAD','pad_token_id',1),('mask_disabled','mask_truncated_completions',False),('vllm_path','use_vllm',True)]:
            obj=trainer();setattr(obj,field,value)
            try:worker.bind_native_stops(obj,{})
            except AssertionError:rejected.append(label)
            else:raise AssertionError(label+' admitted')
        # Execute the actual unchanged wrapper's finally route for return and exception with a private CPU-only original cell.
        restores=[];model=SimpleNamespace(training=False,for_inference=lambda:restores.append('restored'))
        def original(self,*args,**kwargs):assert args==(17,) and kwargs=={'key':'value'};return 'CPU sentinel'
        cell=(lambda v:lambda:v)(original).__closure__[0]
        wrapped=FunctionType(original_outer.__code__,original_outer.__globals__,original_outer.__name__,original_outer.__defaults__,(cell,))
        assert wrapped(SimpleNamespace(model=model),17,key='value')=='CPU sentinel' and restores==['restored']
        def failed(self,*args,**kwargs):raise RuntimeError('retained CPU failure')
        cell=(lambda v:lambda:v)(failed).__closure__[0]
        wrapped=FunctionType(original_outer.__code__,original_outer.__globals__,original_outer.__name__,original_outer.__defaults__,(cell,))
        try:wrapped(SimpleNamespace(model=model))
        except RuntimeError:pass
        else:raise AssertionError('wrapper swallowed original failure')
        assert restores==['restored','restored']
    finally:worker.Path=previous_path
    for name,value in original_class_methods.items():
        if name!='_generate_and_score_completions':assert getattr(core,name) is value
    assert core._generate_and_score_completions is original_outer
    # Strict first rejected CPU-float metadata; no exemption, values/copies or every-token transfers.
    class Saved:
        dtype='torch.float32';requires_grad=False;layout='torch.strided';shape=()
        def __init__(self,device,count=1,floating=True,stride_error=False):self.device=SimpleNamespace(type=device,__str__=lambda:device);self.count=count;self.floating=floating;self.stride_error=stride_error
        def numel(self):return self.count
        def element_size(self):return 4
        def is_floating_point(self):return self.floating
        def stride(self):
            if self.stride_error:raise RuntimeError('no stride')
            return ()
        def detach(self):return self
    hooks=SimpleNamespace(autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=lambda pack,unpack:SimpleNamespace(pack=pack,unpack=unpack))))
    evidence={'saved_tensor_devices':{}};hook=worker.activation_guard(hooks,evidence)
    try:hook.pack(Saved('cpu'))
    except AssertionError:pass
    else:raise AssertionError('CPU scalar escaped unchanged rejection')
    first=evidence['rejected_saved_tensor_metadata'];assert first['shape']==[] and first['numel']==1 and first['nbytes']==4 and len(first['caller_stack'])<=16
    try:hook.pack(Saved('cpu',3))
    except AssertionError:pass
    assert evidence['rejected_saved_tensor_metadata'] is first
    for value in [Saved('cpu',0),Saved('cpu',1,False),Saved('cuda')]:assert hook.pack(value) is value
    fallback={'saved_tensor_devices':{}};hook=worker.activation_guard(hooks,fallback)
    try:hook.pack(Saved('cpu',stride_error=True))
    except AssertionError:pass
    assert fallback['rejected_saved_tensor_metadata']['stride'] is None
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    prior=json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json').read_text())
    for path,digest in prior['source_sha256'].items():assert ref(Path(path))['sha256']==digest
    proof=dict(schema='baseline32k_unsloth_large_GRPO32K_sharded_CPUproof_v4',passed=True,worker=ref(WORKER),protected_worker3=ref(OLD),
        exact_worker_inverse_except_native_stop_binding_entered_metadata_version_and_strict_rejection_metadata=True,
        primary_source_audit=ref(AUDIT),actual_generated_method_source=ref(SOURCE),actual_installed_restore_wrapper=ref(WRAPPER),
        actual_method_body_inverses=edits,actual_private_full_single_turn_CPUfixtures=cases,
        scalar_tokenizer_and_trainer_EOS_unchanged=True,original_max_completion_and_sampling_unchanged=True,
        original_zero_argument_super_class_cells_preserved=True,private_core_bytecode_verified_against_pinned_source=True,
        original_no_wrapped_restore_training_closure_code_globals_and_finally_preserved=True,shared_class_and_method_objects_unmodified=True,
        negative_contract_cases=rejected,strict_CPU_saved_float_metadata_captured_before_same_rejection=True,
        CPU_scalar_no_exemption=True,first_rejection_preserved=True,empty_nonfloat_CUDA_behavior_preserved=True,
        default_off=json.loads(default.stdout),framework_GPU_model_tensor_DSO_Docker_AP_queue_env_Git_network_calls=0,
        synthetic_CPU_semantics_not_numerical_GPU_or_training_quality_qualification=True,seconds=time.monotonic()-began,
        maximum_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=copy.deepcopy(prior)
    prep.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v4',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        status='CPU_NATIVE_STOP_PAD_SEMANTICS_PROVED_RUNTIME_HELD',protected_prior_packet=dict(worker=ref(OLD),PREP=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json')),
        baseline_correctness_candidate='Original native GenerationConfig stop IDs1,106,50 plus directgeneratePAD0, per-instance inclusive first-native-stop crop and both matching truncation sites. Scalartrainer/tokenizerEOS1 andmask_truncatedTrue unchanged. This changes stopping semantics to native contract, not a speedup against the failed mismatched cohort.',
        stop_contract=dict(native_generation_EOS=[1,106,50],native_PAD=0,tokenizer_EOS=1,trainer_EOS=1,mask_truncated_completions=True,
            metadata_witness='At enteredgenerate store requestedEOS/PAD kwargs/config; atreturn fromexistingCPUlists store firstnative-stop/croppedlength/token. No everytokenD2H/kernel/profile hook or cache proof.'),
        strict_activation_guard='First nonempty floating nonCUDA savedtensor records only device/shape/stride/dtype/numel/logicalbytes/requiresgrad/layout/type/max16callerframes, then unchanged rejection. CPUfloat4B scalar is not exempted.',
        preparation=dict(CPU=45,max_RAM_GiB=2,framework_GPU_model_payload_DSO_Docker_env_network_AP_Git_calls=0))
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED='1',HF_HOME='/env/receipts/large-sharded-v4-cache/hf',
        TRITON_CACHE_DIR='/env/receipts/large-sharded-v4-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v4-cache/inductor')
    prep['held_runtime_gates'].append('New parent6 uses original /output paths with root-owned newNVMe bind; permissions/capability/source/input/peer/CUDA placement/9009801000 bounds unchanged. V4_ROOT_ALLOWED required. Actual native-stop output/masks, firstCPUfloat producer andgenuine nonzero update remain runtime outcomes, not CPUqualification.')
    sources=dict(prior['source_sha256'])
    audit=json.loads(AUDIT.read_text())
    for p in [OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json',H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v3.py',
        WORKER,PROOF,Path(__file__).resolve(),AUDIT,SOURCE,WRAPPER,H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py',
        H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v5.json',H/'baseline32k-new-output-NVMe-resource-v1.json']:
        sources[str(p)]=ref(p)['sha256']
    for item in audit['sources'].values():sources[item['path']]=ref(Path(item['path']))['sha256']
    prep['source_sha256']=sources;prep['created_UTC']=datetime.now(timezone.utc).isoformat()
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))


if __name__=='__main__':main()
