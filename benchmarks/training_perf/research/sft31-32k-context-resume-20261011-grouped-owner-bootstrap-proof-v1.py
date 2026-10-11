import ast, hashlib, importlib.util, json, os, resource, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
assert os.sched_getaffinity(0)=={44}
resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30)); resource.setrlimit(resource.RLIMIT_CPU,(180,180))
sys.dont_write_bytecode=True
root=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research'); prefix='sft31-32k-context-resume-20261011-grouped-owner-'
began=time.monotonic(); reads=0
def load(path,name):
 global reads
 source=path.read_bytes(); reads+=len(source); assert reads<32*2**20
 ast.parse(source)
 spec=importlib.util.spec_from_file_location(name,path); obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj); return obj
bootstrap=load(root/(prefix+'bootstrap-v1.py'),'bootstrap_check')
original=bootstrap.pinned('original'); bootstrap.pinned('shards'); bootstrap.pinned('drain')
transport=load(root/(prefix+'transport-v1.py'),'transport_check')
cursor=load(root/(prefix+'cursor-v1.py'),'cursor_check')
proof=load(root/(prefix+'proof-v1.py'),'proof_support')
try: bootstrap.install_meta(None,None,None,None,None)
except ValueError: pass
else: raise AssertionError('default off failed')
# Original private class, descriptor wrappers and original function return are
# executed, while the native tensor operations are deliberately not exercised.
native=NS(_CPU_CACHE={},_GPU_CACHE={},_CPU_PREPARED_MIRROR_ENABLED=False,_native_prepared=object(),_NO_CPU_MIRROR_DEVICE=None)
framework=NS(autograd=NS(Function=type('Function',(),{})))
owner=original.RawOwner(framework,native,None,None,NS(type='cuda'),1,root_admitted=True)
function=original.owner_function(owner); old=function.__dict__['backward']; raw=owner.raw
backend=proof.Backend(0)
def gate(event,error):
 if error: raise error
weights=cursor.GroupWeights(backend,gate,groups=(56,),enabled=True)
obj=transport.GPUTransport.__new__(transport.GPUTransport)
obj.failed=False; obj.replacement=None; obj.owner=owner; obj.original_raw=raw; obj.rows={}
with obj.binding(function,weights):
 weights.begin('forward',56)
 for layer in range(56,60): weights.enter_layer(layer)
 weights.retire(); weights.begin('backward',56)
 with weights.recompute():
  for layer in range(56,60): weights.enter_layer(layer)
 for layer in range(59,55,-1):
  weights.enter_layer(layer)
  assert function.backward(NS(spec={'layer':layer},needs_input_grad=(False,)),None)==(None,None)
 weights.backward_complete(); weights.retire()
assert function.__dict__['backward'] is old and owner.raw is raw and obj.replacement is None
assert len(backend.collectives)==8
report=dict(schema='grouped_owner_native_class_binding_CPU_proof_v1',passed=True,default_off_rejected=True,original_private_autograd_class=True,original_no_input_gradient_branch=True,exact_backward_descriptor_restored=True,exact_owner_raw_binding_restored=True,group_operation_mock_gathers=8,per_VJP_collectives=0,bootstrap_native_dependency_pins_verified=True,actual_native_tensor_math=False,actual_autograd_FSDP_CUDA=False,full_training_bound=False,source_bytes_read=reads,seconds=time.monotonic()-began)
(root/(prefix+'bootstrap-proof-v1.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
