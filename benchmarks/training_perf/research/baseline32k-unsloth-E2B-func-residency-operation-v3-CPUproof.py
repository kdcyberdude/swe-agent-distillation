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
 worker=H/'baseline32k-unsloth-E2B-func-residency-operation-v3-worker.py'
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
 oldworker=H/'baseline32k-unsloth-E2B-func-residency-operation-v2-worker.py'
 new=worker.read_text()
 inverse=new.replace('BASELINE32K_UNSLOTH_E2B_FUNC_RESIDENCY_OP3_ROOT_ALLOWED','BASELINE32K_UNSLOTH_E2B_FUNC_RESIDENCY_OP2_ROOT_ALLOWED').replace('baseline32k_unsloth_E2B_func_residency_operation_actual_v3','baseline32k_unsloth_E2B_func_residency_operation_actual_v2').replace('baseline32k_unsloth_E2B_func_residency_source_v3','baseline32k_unsloth_E2B_func_residency_source_v2')
 original_negative="            if width==1536:\n                row=dict(case='original_outer_savedhooks_incompatibility',saved_tensor_devices={});result['negative_cases'].append(row)\n                values=torch.zeros((2,16),device='cuda',dtype=torch.float32,requires_grad=True)\n                try:\n                    with old.activation_guard(torch,row):original.apply(values,None,ref,None,head,index,mask,advantage,.001,None,1,objective,None)\n                except Exception as error:\n                    row['error']=type(error).__name__+': '+str(error);row['expected_rejection']=('saved tensor hooks' in str(error))\n                else:row['expected_rejection']=False\n                assert row['expected_rejection'];publish()\n"
 retained_negative_inputs="            if width==1536:\n                values=torch.zeros((2,16),device='cuda',dtype=torch.float32,requires_grad=True)\n                negative_inputs=(values,ref,head,index,mask,advantage,objective)\n"
 last_negative="        hook_snapshot('before_original_outer_savedhooks_negative')\n        values,ref,head,index,mask,advantage,objective=negative_inputs\n        row=dict(case='original_outer_savedhooks_incompatibility',hidden_width=1536,saved_tensor_devices={});result['negative_cases'].append(row)\n        try:\n            with old.activation_guard(torch,row):original.apply(values,None,ref,None,head,index,mask,advantage,.001,None,1,objective,None)\n        except Exception as error:\n            row['error']=type(error).__name__+': '+str(error);row['expected_rejection']=('saved tensor hooks' in str(error))\n        else:\n            row['expected_rejection']=None;row['status']='UNKNOWN_cached_native_path_did_not_raise'\n        finally:hook_snapshot('after_original_outer_savedhooks_negative')\n        publish()\n"
 passive_helper="        def hook_snapshot(label):\n            result.setdefault('saved_hook_disabled_message_snapshots',[]).append(dict(label=label,message=torch._C._autograd._saved_tensors_hooks_get_disabled_error_message()))\n        hook_snapshot('before_native_function_construction')\n"
 passive_lines=["                    hook_snapshot(str(width)+':'+name+':before_head_guard')\n", "                hook_snapshot(str(width)+':'+name+':after_case')\n", "        hook_snapshot('after_all_four_positive_attempts')\n"]
 assert inverse.count(retained_negative_inputs)==inverse.count(last_negative)==inverse.count(passive_helper)==1
 inverse=inverse.replace(retained_negative_inputs,original_negative,1).replace(last_negative,'',1).replace(passive_helper,'',1)
 for line in passive_lines:
  assert inverse.count(line)==1;inverse=inverse.replace(line,'',1)
 assert inverse==oldworker.read_text()
 run_node=next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='run')
 main_try=next(n for n in run_node.body if isinstance(n,ast.Try))
 loop=next(n for n in main_try.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='width')
 inner=next(n for n in loop.body if isinstance(n,ast.For))
 assert ast.literal_eval(loop.iter)==(1536,5376)
 assert len(inner.iter.elts)==2 and len(loop.iter.elts)*len(inner.iter.elts)==4
 guard_negative=next(n for n in main_try.body if isinstance(n,ast.Try) and any(isinstance(c,ast.Name) and c.id=='old' for c in ast.walk(n)))
 assert main_try.body.index(guard_negative)>main_try.body.index(loop)
 negatives=[n for n in main_try.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='dict' and any(k.arg=='case' for k in n.value.keywords)]
 assert [next(k.value.value for k in n.value.keywords if k.arg=='case') for n in negatives]==['CPUfloat_functional_boundary_negative','D2H_functional_boundary_negative','original_outer_savedhooks_incompatibility']
 # Execute exact retained tuple assignment and final tuple unpack only; no tensor/framework work.
 retain_if=next(n for n in loop.body if isinstance(n,ast.If) and ast.unparse(n.test)=='width == 1536')
 zeros=object();sentinels={k:object() for k in ['ref','head','index','mask','advantage','objective']}
 fake_zeros=types.SimpleNamespace(zeros=lambda *args,**kwargs:zeros,float32='float32')
 namespace=dict(torch=fake_zeros,width=1536,**sentinels)
 exec(compile(ast.Module(body=[retain_if],type_ignores=[]),'<exact negative input retention>','exec'),namespace)
 kept=namespace['negative_inputs'];assert kept==(zeros,)+tuple(sentinels[k] for k in sentinels)
 for key in sentinels:namespace[key]=object()
 namespace['width']=5376
 exec(compile(ast.Module(body=[retain_if],type_ignores=[]),'<exact later width retention>','exec'),namespace)
 assert namespace['negative_inputs'] is kept
 unpack=next(n for n in main_try.body if isinstance(n,ast.Assign) and isinstance(n.value,ast.Name) and n.value.id=='negative_inputs')
 exec(compile(ast.Module(body=[unpack],type_ignores=[]),'<exact final negative unpack>','exec'),namespace)
 assert namespace['values'] is zeros and all(namespace[k] is sentinels[k] for k in sentinels)
 getter_calls=[]
 fake_tls=types.SimpleNamespace(_C=types.SimpleNamespace(_autograd=types.SimpleNamespace(_saved_tensors_hooks_get_disabled_error_message=lambda:getter_calls.append('read') or None)))
 snapshot_ns=dict(torch=fake_tls,result={})
 snapshot_node=next(n for n in main_try.body if isinstance(n,ast.FunctionDef) and n.name=='hook_snapshot')
 exec(compile(ast.Module(body=[snapshot_node],type_ignores=[]),'<exact passive hook snapshot>','exec'),snapshot_ns)
 snapshot_ns['hook_snapshot']('test')
 assert getter_calls==['read'] and snapshot_ns['result']['saved_hook_disabled_message_snapshots']==[dict(label='test',message=None)]
 assert '_saved_tensors_hooks_enable' not in new and '_saved_tensors_hooks_disable(' not in new
 assert "row['expected_rejection']=None;row['status']='UNKNOWN_cached_native_path_did_not_raise'" in new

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
 report=dict(schema='baseline32k_unsloth_E2B_func_residency_operation_CPUproof_v3',passed=True,worker=pin(worker),guard_source=pin(guard_source),generated_source=pin(generated),full_module_compile_without_exec=True,namespace_builtins_is_normal_exec_mapping=True,native_scope_builtin_smoke=True,whole_v2_inverse_except_negative_order_passive_reads_and_identity=True,all_four_positive_attempts_before_all_negatives=True,unsupported_hook_negative_last=True,retained_original_width1536_negative_inputs_identity=True,passive_TLS_getter_only=True,cached_negative_without_rejection_UNKNOWN=True,native_full_context_code_identity=True,exact_ctx_same_tensor_save_delegation=True,exact_native_forward_backward_delegation=True,CUDA_boundary_CPUfloat_integer_nested_reject=rejected,empty_metadata_original_contract_unchanged=True,strict_original_saved_guard_source_unchanged=True,no_hooks_inside_native_func=True,tolerances_declared_before_GPU=probe.TOLERANCES,default_off=True,framework_GPU_Docker_AP_model_tensor_calls=0)
 out=H/'baseline32k-unsloth-E2B-func-residency-operation-v3-CPUproof.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
if __name__=='__main__':main()
