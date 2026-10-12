"""CPU-only exact worker routes and bounds; synthetic facades, no runtime qualification."""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace, ModuleType

HERE=Path(__file__).resolve().parent
WORKER=HERE/'baseline32k-unsloth-GRPO-reference-worker-v3.py'
PROOF=HERE/'baseline32k-unsloth-GRPO-reference-CPUproof-v3.json'
PREP=HERE/'baseline32k-unsloth-GRPO-reference-PREP-v3.json'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

class Tensor:
    copies=0
    dtype='CPU_facade_float32'
    def __init__(self,values,shape=None,count=None):self.values=list(values);self.shape=shape or (len(values),);self.count=count
    def detach(self):return self
    def cpu(self):Tensor.copies+=1;return self
    def clone(self):return Tensor(self.values,self.shape,self.count)
    def contiguous(self):return self
    def float(self):return self
    def square(self):return Tensor([x*x for x in self.values])
    def sum(self):return sum(self.values)
    def any(self):return any(self.values)
    def all(self):return all(self.values)
    def reshape(self,*_):return self
    def tolist(self):return self.values
    def numel(self):return self.count if self.count is not None else math.prod(self.shape)
    def element_size(self):return 4
    def view(self,*_):return self
    def numpy(self):return self
    def tobytes(self):return b''.join(struct.pack('f',float(x)) for x in self.values)
    def __sub__(self,other):return Tensor([a-b for a,b in zip(self.values,other.values)])
    def __ne__(self,other):return Tensor([x!=other for x in self.values])
    def __getitem__(self,key):return Tensor(self.values,(self.shape[0],self.shape[1]-(key[1].start or 0)))

class RNG:
    def __init__(self):self.value=7
    def get_state(self):return ('facade',[self.value],0,0,0)
    def set_state(self,state):self.value=state[1][0]
    def seed(self,value):self.value=value

class Torch:
    Tensor=Tensor
    uint8='facade_uint8'
    def __init__(self):self.rng=3;self.gpu_rng=4;self.cuda=SimpleNamespace(synchronize=lambda:None,get_rng_state_all=self.get_gpu,set_rng_state_all=self.set_gpu)
    def get_rng_state(self):return Tensor([self.rng])
    def set_rng_state(self,value):self.rng=value.values[0]
    def get_gpu(self):return [Tensor([self.gpu_rng])]
    def set_gpu(self,values):self.gpu_rng=values[0].values[0]
    def equal(self,a,b):return a.values==b.values
    def isfinite(self,tensor):return Tensor([math.isfinite(x) for x in tensor.values])
    def no_grad(self):
        from contextlib import nullcontext
        return nullcontext()
    def save(self,value,path):Path(path).write_bytes(b'CPU_FACADE_ONLY')

def run():
    began=time.monotonic()
    if PROOF.exists():assert json.loads(PROOF.read_text())['worker']['sha256']==ref(WORKER)['sha256']
    queue=HERE.parent/'gpu_queue.py'
    assert ref(queue)['sha256']=='1221125e0ed6aa115c6559247b57cd067789fe3325f33dd1ba642d052263c33b'
    module=load(WORKER,'_stock100_source_only');old=load(HERE/'baseline32k-unsloth-GRPO-functional-v2.py','_protected_functional2_source')
    tree=ast.parse(WORKER.read_text());oldtree=ast.parse((HERE/'baseline32k-unsloth-GRPO-functional-v2.py').read_text())
    official=(HERE/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes();program,changes=module.program(official);oldprogram,_=old.program(official)
    assert program.replace('/output/work/model','/env/receipts/GRPO-functional-v2-work/model').replace('/output/work/trainer','/env/receipts/GRPO-functional-v2-work/trainer')==oldprogram
    for name in ('bind_text_processor',):
        a=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        b=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert ast.dump(a)==ast.dump(b)
    assert 'max_steps = 100' in program and 'loss_type = \'bnpo\'' in program and 'warmup_ratio = 0.1' in program
    code=WORKER.read_text();assert 'state.global_step>=2' not in code and 'save_pretrained_merged' not in code
    assert module.MAX_FILE_PAYLOAD==380*2**20 and module.MAX_OUTPUT==512*2**20 and module.MAX_SECONDS==7000
    assert 248315904<module.MAX_FILE_PAYLOAD and 248315904+2*62078976+8*2**20<module.MAX_OUTPUT
    assert "os.sched_getaffinity(0)=={0,1,2,3}" in code and 'BASELINE32K_UNSLOTH_GRPO_REFERENCE_ROOT_ALLOWED' in code
    assert 'np.random.seed(seed)' in code and 'A_sha256' in code and 'B_sha256' in code
    nested={n.name:n for n in ast.walk(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')) if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    torch=Torch();result=dict(steps=[],loss_inputs=[],verified_genuine_GRPO_updates=0,rewards=[],reward_groups=[])
    param=Tensor([1.,2.]);param.grad=Tensor([.25,.5]);trainable={'lora_A':param};publishes=[]
    scope=dict(TrainerCallback=object,torch=torch,trainable=trainable,result=result,MAX_STEPS=100,MAX_LOSS_ROWS=400,MAX_REWARD_ROWS=800,
        deadline=lambda:None,time=time,utc=module.utc,publish=lambda:publishes.append(True),hashlib=hashlib,json=json,math=math)
    for name in ('Audit','observed_loss','reward_wrapper','observe_method'):
        exec(compile(ast.Module(body=[nested[name]],type_ignores=[]),str(WORKER)+':actual '+name,'exec'),scope)
    args=SimpleNamespace(gradient_accumulation_steps=2);state=SimpleNamespace(global_step=0);control=SimpleNamespace(should_training_stop=False,should_save=True)
    inputrow=dict(coverage_known=True,finite_advantages=True,nonzero_advantages=True,active_completion_tokens=8)
    audit=scope['Audit']();copy_events=[]
    for step in range(1,101):
        result['loss_inputs'].extend([inputrow.copy(),inputrow.copy()]);optimizer=SimpleNamespace(param_groups=[{'lr':0 if step==1 else .001}])
        audit.on_step_begin(args,state,control);before=Tensor.copies;audit.on_pre_optimizer_step(args,state,control,optimizer=optimizer)
        if step>1:param.values=[x+.01 for x in param.values]
        audit.on_optimizer_step(args,state,control);state.global_step=step;audit.on_step_end(args,state,control)
        if Tensor.copies>before:copy_events.append(step)
        assert control.should_training_stop==(step==100)
    assert copy_events==[2,100] and result['verified_genuine_GRPO_updates']==2
    assert sum(x['genuine_effective_update'] is None for x in result['steps'])==98
    try:audit.on_step_begin(args,state,control);raise RuntimeError('101st update admitted')
    except AssertionError:pass
    calls=[];scope['original_loss']=lambda *a,**k:calls.append((a,k)) or 'unchanged-loss'
    inputs={'advantages':Tensor([1.,-1.]),'completion_mask':Tensor([1.,1.]),'prompt_mask':Tensor([1.,1.]),'completion_ids':Tensor([5,6])}
    assert scope['observed_loss'](SimpleNamespace(training=True),inputs)=='unchanged-loss' and len(calls)==1
    assert result['loss_inputs'][-1]['host_call_seconds']>=0
    scope['scope']={name:(lambda completions,**kwargs:[1.,2.]) for name in ('function_works','no_cheating','correctness_check','speed_check')}
    completions=[[{'role':'assistant','content':'code1'}],[{'role':'assistant','content':'code2'}]]
    for name in ('function_works','no_cheating','correctness_check','speed_check'):assert scope['reward_wrapper'](name)(completions)==[1.,2.]
    assert result['reward_groups'][-1]['population_std']==2.0
    actor=SimpleNamespace(generate=lambda **k:Tensor([1.],(2,5)));rows=[];original=scope['observe_method'](actor,'generate',rows)
    output=actor.generate(input_ids=Tensor([1.],(2,3)));assert rows[0]['batch_rows']==2 and rows[0]['output_token_slots']==4 and callable(original)
    # Execute the whole actual heldout route with synthetic model/tokenizer/RNG facades.
    np=SimpleNamespace(random=RNG(),array_equal=lambda a,b:a==b,finfo=lambda _:SimpleNamespace(eps=2.22e-16),float64='float64',matmul=lambda A,B:0)
    saved_tokenizer=SimpleNamespace(padding_side='right')
    inner=SimpleNamespace(training=True,gradient_checkpointing='unsloth',config=SimpleNamespace(use_cache=False),_saved_temp_tokenizer=saved_tokenizer)
    class Model:
        training=True
        def modules(self):return [inner]
        def generate(self,**kwargs):
            inner.training=False;inner.gradient_checkpointing=False;inner._flag_for_generation=True;inner.config.use_cache=True
            saved_tokenizer.padding_side='left';os.environ['UNSLOTH_RETURN_LOGITS']='1';torch.rng+=1;torch.gpu_rng+=1;np.random.value+=1;random.random()
            return Tensor([1.],(1,7))
        def for_training(self,**kwargs):inner.training=True;inner.gradient_checkpointing=kwargs['use_gradient_checkpointing']
    class Batch(dict):
        def to(self,*_):return self
    class Tokenizer:
        def apply_chat_template(self,*a,**k):return 'same task'
        def __call__(self,*a,**k):return Batch(input_ids=Tensor([1.],(1,3)))
        def batch_decode(self,*a,**k):return ['```python\ndef matmul(A, B): return A\n```']
    matrices=[]
    def generate_matrices(seed,n):
        assert np.random.value==seed;A=Tensor([float(seed),float(n)]);B=Tensor([float(seed+1)])
        matrices.append((seed,n,A.tobytes(),B.tobytes()));return A,[[1.]],B,[[1.]]
    from contextlib import nullcontext
    evalscope=dict(np=np,prompt='same task',extract_function=lambda _: 'validcode',check_only_stdlib_imports=lambda _:(True,{}),
        create_locked_down_function=lambda _:lambda A,B:A,generate_random_matrices=generate_matrices,time_limit=lambda _:nullcontext(),calculate_difference=lambda *_:(0.,0.))
    heldout_result={'heldout':[]};rng_before=(random.getstate(),np.random.get_state(),torch.get_rng_state().values,torch.get_gpu()[0].values)
    for label in ('before','after'):module.heldout(evalscope,Model(),Tokenizer(),torch,heldout_result,label)
    assert matrices[:2]==matrices[2:] and all(x['passed'] and x['actual_rng_equal'] for x in heldout_result['heldout'])
    assert (random.getstate(),np.random.get_state(),torch.get_rng_state().values,torch.get_gpu()[0].values)==rng_before
    assert inner.training is True and inner.gradient_checkpointing=='unsloth' and inner.config.use_cache is False and '_flag_for_generation' not in vars(inner)
    assert saved_tokenizer.padding_side=='right'
    # Exercise actual checkpoint helper with fake serialization, while retaining real file/aggregate guards.
    peft=ModuleType('peft');safe=ModuleType('safetensors');safe_torch=ModuleType('safetensors.torch')
    adapter=Tensor([1.,2.],count=62078976);peft.get_peft_model_state_dict=lambda *a,**k:{'lora_A':adapter}
    safe_torch.save_file=lambda values,path,metadata:Path(path).write_bytes(b'CPU_FACADE_ONLY')
    previous={k:sys.modules.get(k) for k in ('peft','safetensors','safetensors.torch')}
    sys.modules.update({'peft':peft,'safetensors':safe,'safetensors.torch':safe_torch})
    original_work,original_output=module.WORK,module.OUTPUT
    try:
        with tempfile.TemporaryDirectory(prefix='stock100-cpu44-proof-') as temporary:
            module.OUTPUT=Path(temporary)/'reference.json';module.WORK=Path(temporary)/'work';module.WORK.mkdir()
            config=SimpleNamespace(save_pretrained=lambda directory:(directory/'adapter_config.json').write_text('{}'))
            model=SimpleNamespace(peft_config={'default':config});ckpt={'checkpoints':[]}
            module.checkpoint(model,None,SimpleNamespace(global_step=0),torch,np,'initial',ckpt)
            assert not (module.WORK/'checkpoints/initial/adapter_model.safetensors').exists()
            optim=SimpleNamespace(state_dict=lambda:{'state':Tensor([1.],count=2*62078976//4)})
            module.checkpoint(model,optim,SimpleNamespace(global_step=100),torch,np,'final',ckpt)
            assert (module.WORK/'checkpoints/final/adapter_model.safetensors').exists() and ckpt['checkpoints'][-1]['adapter_tensor_bytes']==248315904
            huge=SimpleNamespace(state_dict=lambda:{'state':Tensor([1.],count=90*2**20)})
            try:module.checkpoint(model,huge,SimpleNamespace(global_step=1),torch,np,'overflow',ckpt);raise RuntimeError('aggregate overflow admitted')
            except AssertionError:pass
    finally:
        module.WORK,module.OUTPUT=original_work,original_output
        for key,value in previous.items():
            if value is None:sys.modules.pop(key,None)
            else:sys.modules[key]=value
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    source_manifest=HERE.parents[1]/'results/training_perf/unsloth-reference-package-source-v4/manifest.json'
    data=dict(schema='baseline32k_unsloth_GRPO_reference_CPUproof_v3',passed=True,worker=ref(WORKER),protected_functional2=ref(HERE/'baseline32k-unsloth-GRPO-functional-v2.py'),
        official=ref(HERE/'baseline32k-unsloth-GRPO-official-v1.py'),official_selected_cells_math_unchanged=True,text_processor_AST_identical=True,
        actual_worker_Audit_100step_route=True,stop2_removed=True,step101_rejected=True,actual_delta_audit_steps=copy_events,
        intermediate_update_coverage_unknown=98,actual_observed_loss_route=True,actual_reward_wrapper_route_original_return_unchanged=True,
        actual_generation_observer_route=True,actual_full_heldout_route=True,fixed_matrix_values_prepost_equal=True,RNG_and_mode_restored=True,
        actual_checkpoint_route_with_fake_serializer=True,known_FP32_adapter_bytes=248315904,initial_full_adapter_absent=True,
        standard_final_adapter_and_optimizer_route=True,aggregate_overflow_rejected_before_final_adapter_write=True,
        default_off=json.loads(default.stdout),framework_GPU_model_Docker_payload_calls=0,synthetic_facades_not_runtime_numerical_or_quality_qualification=True,
        actual_installed_package_source_manifest=ref(source_manifest),reference_queue_helper=ref(queue),
        queue7200_cap_verification_scope='Exact fresh helper digest checked; root independently reports18CPUtests and idle/all7lease-locked dispatcher recycle. This proof performs noqueue/AP operation.',
        retained_CPU_preflight_failures=[dict(source_sha256='1be3e22130ce322170cf3aa13c65ea02bb0b44cec18eb0fa98b2dc98faecf062',error="AttributeError: synthetic Tensor facade missing dtype; real runtime tensor always has dtype. Corrected facade only.")],seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),proof=ref(PROOF),seconds=data['seconds'])))

if __name__=='__main__':run()
