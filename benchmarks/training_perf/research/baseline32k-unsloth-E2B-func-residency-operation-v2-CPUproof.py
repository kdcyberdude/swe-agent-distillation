"""CPU-only composed-probe source and exact residency-wrapper semantics."""
import ast,builtins,hashlib,importlib.util,json,os,subprocess,sys,types
from pathlib import Path
H=Path(__file__).resolve().parent
ROOT=H.parents[2]
def pin(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def main():
 assert os.sched_getaffinity(0)=={44}
 worker=H/'baseline32k-unsloth-E2B-func-residency-operation-v2-worker.py'
 guard_source=H/'baseline32k-unsloth-E2B-func-residency-operation-v1-guard.py'
 generated=ROOT/'benchmarks/results/training_perf/unsloth103-trainer-resume-source-v1/UnslothGRPOTrainer.py'
 probe=load(worker,'_cpu_native_func_probe');guard=load(guard_source,'_cpu_exact_functional_guard7')
 text=generated.read_text();assert hashlib.sha256(text.encode()).hexdigest()=='2a8bb6002dc50d9dba4a51f0766a2d89e0856090a7bcf8468f75a325d6f96c57'
 fake=types.SimpleNamespace();head,loss,forward,backward=probe.native_functions(text,fake,{})
 assert all(fn.__globals__['__builtins__'] is builtins.__dict__ for fn in (head,loss,forward,backward))
 normal={};exec('def normal_builtin(): return len(range(3))',normal)
 assert normal['__builtins__'] is head.__globals__['__builtins__']
 smoke=types.FunctionType(normal['normal_builtin'].__code__,head.__globals__)
 assert smoke()==3
 oldworker=H/'baseline32k-unsloth-E2B-func-residency-operation-v1-worker.py'
 new=worker.read_text();inverse=new.replace('import argparse,ast,builtins,','import argparse,ast,',1).replace('scope.update(__builtins__=builtins.__dict__,','scope.update(',1).replace('BASELINE32K_UNSLOTH_E2B_FUNC_RESIDENCY_OP2_ROOT_ALLOWED','BASELINE32K_UNSLOTH_E2B_FUNC_RESIDENCY_OP1_ROOT_ALLOWED').replace('baseline32k_unsloth_E2B_func_residency_operation_actual_v2','baseline32k_unsloth_E2B_func_residency_operation_actual_v1').replace('baseline32k_unsloth_E2B_func_residency_source_v2','baseline32k_unsloth_E2B_func_residency_source_v1')
 assert inverse==oldworker.read_text()

 full=compile(text,str(probe.GENERATED),'exec',dont_inherit=True)
 def child(code,name):return next(x for x in code.co_consts if isinstance(x,types.CodeType) and x.co_name==name)
 cls=child(full,'UnslothEfficientGRPO')
 assert head.__code__ is not child(full,'chunked_hidden_states_selective_log_softmax')
 for actual,expected in [(head,child(full,'chunked_hidden_states_selective_log_softmax')),(loss,child(full,'grpo_compute_loss')),(forward,child(cls,'forward')),(backward,child(cls,'backward'))]:
  assert actual.__code__.co_code==expected.co_code and actual.__code__.co_exceptiontable==expected.co_exceptiontable and actual.__code__.co_freevars==expected.co_freevars
 class Tensor:
  def __init__(self,device='cuda',count=1):self.device=types.SimpleNamespace(type=device);self.shape=(count,);self.dtype='float32';self.requires_grad=True;self.count=count
  def numel(self):return self.count
 fake.Tensor=Tensor
 good=Tensor();ctx=types.SimpleNamespace(saved_tensors=())
 def save(*values):ctx.saved_tensors=values;return None
 ctx.save_for_backward=save;record={}
 def native(actual_ctx,*args,**kwargs):
  assert actual_ctx is ctx
  actual_ctx.upstream_scale=None;actual_ctx.save_for_backward(args[0]);return args[0]
 output=guard.functional_forward_with_guard(fake,native,ctx,(good,),{},record)
 assert output is good and ctx.saved_tensors==(good,) and ctx.upstream_scale is None
 def native_backward(ctx,*args,**kwargs):return ctx.saved_tensors[0]
 assert guard.functional_backward_with_guard(fake,native_backward,ctx,(),{},record) is good
 rejected=[]
 for label,values in [('CPUfloat',Tensor('cpu')),('CPUinteger',Tensor('cpu')),('nestedCPU',{'inside':[Tensor('cpu')]})]:
  try:guard.functional_cuda_boundary(fake,values,record,label)
  except AssertionError:rejected.append(label)
  else:raise AssertionError(label)
 guard.functional_cuda_boundary(fake,Tensor('cpu',0),record,'empty_metadata')
 old=load(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v6.py','_cpu_frozen_guard6')
 def method(path,name):return ast.get_source_segment(path.read_text(),next(x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name==name))
 assert method(guard_source,'activation_guard')==method(H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v6.py','activation_guard')
 for name in ['functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard']:
  source=method(guard_source,name);assert 'saved_tensors_hooks' not in source and 'disable_saved_tensors_hooks' not in source
 default=subprocess.run([sys.executable,'-B',str(worker)],capture_output=True,text=True,timeout=5);assert default.returncode==0 and json.loads(default.stdout)['framework_GPU_Docker_calls']==0 and not default.stderr
 report=dict(schema='baseline32k_unsloth_E2B_func_residency_operation_CPUproof_v2',passed=True,worker=pin(worker),guard_source=pin(guard_source),generated_source=pin(generated),full_module_compile_without_exec=True,namespace_builtins_is_normal_exec_mapping=True,native_scope_builtin_smoke=True,whole_v1_inverse_except_builtins_and_identity=True,native_full_context_code_identity=True,exact_ctx_same_tensor_save_delegation=True,exact_native_forward_backward_delegation=True,CUDA_boundary_CPUfloat_integer_nested_reject=rejected,empty_metadata_original_contract_unchanged=True,strict_original_saved_guard_source_unchanged=True,no_hooks_inside_native_func=True,tolerances_declared_before_GPU=probe.TOLERANCES,default_off=True,framework_GPU_Docker_AP_model_tensor_calls=0)
 out=H/'baseline32k-unsloth-E2B-func-residency-operation-v2-CPUproof.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
if __name__=='__main__':main()
