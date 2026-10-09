"""Bounded CPU checkpoint contract proof; full CUDA install eligibility stays held."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import threading
import time
import types

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='sft31-current-raw-q59-localization-resume-20261010-'
START=time.monotonic()
PLUGIN=HERE/(PREFIX+'capture-v1.py')
PREP=HERE/(PREFIX+'preparation-v1.json')
RESULT=HERE/(PREFIX+'checkpoint-CPU-proof-v1.json')
assert hashlib.sha256(PLUGIN.read_bytes()).hexdigest()=='1693551436415e8aab574557de6a0dd8d8bb6a28085f8397032f1e141f31b586'
assert hashlib.sha256(PREP.read_bytes()).hexdigest()=='679d61ac1f1fc4f58a18f2f209f4bd2ee986238ae90b24dab06662b8a6e18020'
plan=json.loads(PREP.read_text())
paths=[ROOT/'grpo_workstation_lab/adapters'/name for name in (
    'qat_actor_native_marlin_linear_v4.py','qat_bf16_recomputed_policy_v1.py','qat_recomputed_qv_norm_policy_v1.py')]
for path in paths:assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['source_sha256'][str(path)]
import torch
import torch.utils.checkpoint as checkpoint_module
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
assert not torch.cuda.is_initialized()
spec=importlib.util.spec_from_file_location('q59_frozen_CPU_contract',PLUGIN)
plugin=importlib.util.module_from_spec(spec);spec.loader.exec_module(plugin)

def source_object(path,name,namespace):
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[name]

def native_backend(inputs,spec):
    # Supplies CPU execution only; original CUDA Marlin arithmetic is not evaluated.
    return torch.nn.functional.linear(inputs,spec['CPU_test_weight'])

native=source_object(paths[0],'NativeMarlinFixedBase',{'torch':torch,'require':plugin.require,'_native_forward':native_backend})
lora_forward=source_object(paths[1],'bf16_lora_forward',{})
recomputed=source_object(paths[2],'RecomputedLoRA',{'torch':torch,'ChunkedLoRA':torch.nn.Module,'checkpoint':checkpoint_module.checkpoint})
chunk_module=types.ModuleType('qat_chunked_qv_policy_v1');chunk_module.TOKEN_CHUNK=3
old_chunk_module=sys.modules.get('qat_chunked_qv_policy_v1')
sys.modules['qat_chunked_qv_policy_v1']=chunk_module
torch.manual_seed(71)
weight=torch.randn(6,5376,dtype=torch.bfloat16)/32
initial_A=torch.randn(32,5376,dtype=torch.bfloat16)/32
initial_X=torch.randn(1,5,5376,dtype=torch.bfloat16)/8
incoming=torch.randn(1,5,6,dtype=torch.bfloat16)/8

class Base(torch.nn.Module):
    def forward(self,inputs):return native.apply(inputs,weight,{'shape':tuple(weight.shape),'CPU_test_weight':weight})

class CPUObservation(plugin.Scope):
    # Exact patch(), hooks and W observer run unchanged. Only CUDA retain() is replaced.
    def retain(self,record_id,name,value):
        with torch.no_grad():
            assert not torch.is_grad_enabled() and value.device.type=='cpu' and value.dtype==torch.bfloat16
            key=record_id+'|'+name;assert key not in self.values
            cpu=value.detach().contiguous()
            assert bool(torch.isfinite(cpu).all())
            self.values[key]=cpu
            self.records[record_id]['tensors'][name]={'shape':list(value.shape),'represented_sha256':hashlib.sha256(cpu.view(torch.uint8).numpy().tobytes()).hexdigest()}

def run(observed):
    module=recomputed.__new__(recomputed);torch.nn.Module.__init__(module)
    module.lora_A=torch.nn.Linear(5376,32,bias=False,dtype=torch.bfloat16)
    module.lora_B=torch.nn.Linear(32,6,bias=False,dtype=torch.bfloat16)
    with torch.no_grad():module.lora_A.weight.copy_(initial_A);module.lora_B.weight.zero_()
    module.base_layer=Base();module.scaling=2.;module._original_forward=lora_forward
    x=initial_X.clone().requires_grad_()
    scope=None;original_methods=(native.forward,native.backward)
    if observed:
        scope=CPUObservation.__new__(CPUObservation)
        scope.torch=torch;scope.mode='control';scope.rank=3;scope.local=threading.local()
        scope.records={};scope.values={};scope.patched=[];scope.source_inverses=[]
        scope.handles=[];scope.methods=[];scope.projections={'tiny_q':module};scope.context={'CPU_test_only':True}
        scope.calls={'tiny_q':0};scope.closed=False
        def routed(target,inputs):
            if scope.calls['tiny_q']>=2:return lora_forward(target,inputs)
            part=scope.calls['tiny_q'];scope.calls['tiny_q']+=1
            assert tuple(inputs.shape)==(1,3 if part==0 else 2,5376)
            record='tiny_q:'+str(part)
            scope.records[record]={'name':'tiny_q','part':part,'input_object_id':id(inputs),'spec':{'shape':tuple(weight.shape)},'tensors':{},'backward_completed':False}
            scope.retain(record,'X',inputs);scope.local.record=record
            try:return lora_forward(target,inputs)
            finally:scope.local.record=None
        module._original_forward=routed;scope.methods.append((module,lora_forward,routed))
        scope.handles.extend((module.lora_A.register_forward_hook(scope.A_hook('tiny_q')),module.lora_B.register_forward_hook(scope.B_hook('tiny_q'))))
        scope.patch(native)
    frames=[];matmul_count=0
    old_hook=checkpoint_module._checkpoint_hook;old_matmul=torch.Tensor.matmul
    class CountingCheckpointHook(old_hook):
        def __init__(self,frame):
            super().__init__(frame)
            count={'packed':0,'unpacked':0};frames.append(count)
            original_pack,original_unpack=self.pack_hook,self.unpack_hook
            def pack(tensor):count['packed']+=1;return original_pack(tensor)
            def unpack(holder):count['unpacked']+=1;return original_unpack(holder)
            self.pack_hook,self.unpack_hook=pack,unpack
    def counted_matmul(tensor,other):
        nonlocal matmul_count
        matmul_count+=1
        return old_matmul(tensor,other)
    checkpoint_module._checkpoint_hook=CountingCheckpointHook;torch.Tensor.matmul=counted_matmul
    try:
        output=module(x)
        output.backward(incoming)
        tensors={'Y':output.detach().clone(),'gX':x.grad.detach().clone(),'gA':module.lora_A.weight.grad.detach().clone(),'gB':module.lora_B.weight.grad.detach().clone()}
        assert all(bool(torch.isfinite(t).all()) for t in tensors.values())
        assert bool(tensors['gA'].eq(0).all()) and bool(tensors['gB'].ne(0).any())
        evidence={'checkpoint_frames':frames,'VJP_matmul_calls':matmul_count,'finite':True,'LoRA_A_gradient_zero':True,'LoRA_B_gradient_nonzero':True}
        if scope:
            evidence.update({'observed_W_unpack_seams':len([r for r in scope.records.values() if 'W_witness_record' in r]),
                             'both_original_backward_calls_observed':all(r['backward_completed'] for r in scope.records.values()),
                             'complete_CPU_observations':[sorted(r['tensors']) for r in scope.records.values()],
                             'whole_backward_inverse':scope.source_inverses[0]['whole_backward_inverse']})
        return tensors,evidence
    finally:
        checkpoint_module._checkpoint_hook=old_hook;torch.Tensor.matmul=old_matmul
        if scope:
            restored=scope.finish(False)
            assert restored['observers_restored'] and native.forward is original_methods[0] and native.backward is original_methods[1]
            assert module._original_forward is lora_forward and not module.lora_A._forward_hooks and not module.lora_B._forward_hooks
            assert not scope.patched and not scope.methods and not scope.handles and not scope.values

try:
    baseline,control=run(False);candidate,observed=run(True)
    exact={name:bool(torch.equal(baseline[name],candidate[name])) for name in baseline}
    assert all(exact.values()) and control['checkpoint_frames']==observed['checkpoint_frames']
    assert control['VJP_matmul_calls']==observed['VJP_matmul_calls']==2
    assert observed['observed_W_unpack_seams']==2 and observed['whole_backward_inverse']
    assert not torch.cuda.is_initialized()
    report={'schema':'q59_frozen_checkpoint_tiny_CPU_contract_v1','status':'TINY_CPU_CHECKPOINT_CONTRACT_PASS_FULL_CUDA_INSTALL_HELD',
      'source_sha256':{str(PLUGIN):hashlib.sha256(PLUGIN.read_bytes()).hexdigest(),str(PREP):hashlib.sha256(PREP.read_bytes()).hexdigest(),str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},
      'runtime':{'torch':torch.__version__,'CPU_affinity':sorted(__import__('os').sched_getaffinity(0)),'torch_math_threads':torch.get_num_threads(),'CUDA_initialized':False,'wall_seconds':time.monotonic()-START,'max_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},
      'control':control,'observed':observed,'exact_output_and_gradients':exact,'observer_restoration_pass':True,
      'executed_scope':'Unchanged frozen Scope.patch(), observe_weight(), A_hook(), B_hook(); original NativeMarlinFixedBase forward/backward, bf16_lora_forward and RecomputedLoRA.forward with actual nonreentrant Torch checkpoint. Tiny CPU backend F.linear only; two chunks3+2, out6, width5376, LoRA32/Bzero. Internal checkpoint pack/unpack callbacks counted, and original checkpoint savedcount validation completed backward.',
      'limited_scope_changes':['CPU retain callback substitutes for the CUDA-only retain guard; all copies/finite/hash checks execute under no_grad.','CPU routing uses tiny3+2 chunks; actual1024+201 source install not executed.','Original native CUDA Marlin forward supplied by minimal CPU F.linear backend.','Scope.__init__/install/finish(True) fullspec/output/cost gates not executed.'],
      'missing_actual_runtime_gates':['Actual CUDA BF16 capture with original q59/q58 geometry1225x5376 and1024+201 chunking.','Full install source/spec/lease/UUID/caps/checkpoint savedcount guards plus actual fixture source/data joins.','Safetensors512MiB and wholejob1.5GiB output caps and real owner/cache cleanup.'],
      'full_fixture_eligible':False,'numerical_qualified':False,'pilot_training_quality_qualified':False,'performance_qualified':False,'dispatch_allowed':False}
    RESULT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'status':report['status'],'wall_seconds':report['runtime']['wall_seconds'],'max_RSS_bytes':report['runtime']['max_RSS_bytes'],'checkpoint_frames':control['checkpoint_frames'],'exact':exact,'result':str(RESULT)}))
finally:
    if old_chunk_module is None:sys.modules.pop('qat_chunked_qv_policy_v1',None)
    else:sys.modules['qat_chunked_qv_policy_v1']=old_chunk_module
