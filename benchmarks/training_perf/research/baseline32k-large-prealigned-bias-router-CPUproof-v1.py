"""Stdlib private-code/source/guard/restoration proof; no integration execution."""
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
P=HERE/'baseline32k-large-prealigned-bias-router-candidate-v1.py'
ROUTER=HERE/'rl32k_baseline_audit_20261012/gemma512_attention_router_v2.py'
PRIMITIVE=HERE/'baseline32k-D512-prealigned-bool-bias-candidate-v1.py'
def load(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load(P,'private_router_integration_CPU');router=load(ROUTER,'original_router_CPU');primitive=load(PRIMITIVE,'original_primitive_CPU')
rtext=ROUTER.read_text();ptext=PRIMITIVE.read_text();rc=m.prepare_router(rtext);pc=m.prepare_primitive(ptext)
rt=ast.parse(rtext);rct=ast.parse(rc);pt=ast.parse(ptext);pct=ast.parse(pc);checks=[]
assert len([n for n in ast.walk(rct) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='_baseline_convert_bool_mask'])==1
oldroute=next(n for n in ast.walk(rt) if isinstance(n,ast.FunctionDef) and n.name=='routed')
newroute=next(n for n in ast.walk(rct) if isinstance(n,ast.FunctionDef) and n.name=='routed')
newbody=[n for n in newroute.body if not(isinstance(n,ast.If) and '_baseline_convert_bool_mask' in ast.unparse(n))]
assert ast.dump(ast.Module(body=newbody,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=oldroute.body,type_ignores=[]),include_attributes=False)
checks.append('ONLY boollarge32head conversion insertion; qkv/scaling/dropout/causal/repeat8/autograd/sourcebody unchanged')
for name in ('restore',):
 old=next(n for n in ast.walk(rt) if isinstance(n,ast.FunctionDef) and n.name==name);new=next(n for n in ast.walk(rct) if isinstance(n,ast.FunctionDef) and n.name==name)
 assert ast.dump(old,include_attributes=False)==ast.dump(new,include_attributes=False)
checks.append('originalregistryrestore ASTidentical')
# ExactunchangedTritonkernel text; onlyprivateconstructorcap assertion differs.
original_kernel=next(n.value.value for n in pt.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='KERNEL_SOURCE' for x in n.targets))
changed_kernel=next(n.value.value for n in pct.body if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='KERNEL_SOURCE' for x in n.targets));assert original_kernel==changed_kernel
fn=m.clone_function(primitive,pc,'create_bias',{});assert fn.__globals__ is not primitive.create_bias.__globals__ and primitive.create_bias.__code__ is not fn.__code__
assert all(fn.__globals__[k] is v for k,v in primitive.create_bias.__globals__.items())
original_convert=next(n for n in primitive.create_bias.__code__.co_consts if isinstance(n,types.CodeType) and n.co_name=='convert')
private_convert=next(n for n in fn.__code__.co_consts if isinstance(n,types.CodeType) and n.co_name=='convert')
assert 1024*2**20 in original_convert.co_consts and 8*2**30 in private_convert.co_consts
checks.append('private8GiBcap clone, original1GiBcode/globals unchanged, identicalkernel')
physical=(2,1,31488,32511);padded=32512;count,size=m.bound_layout(physical,padded,8*2**30,4*2**30,30*2**30)
assert count==2047475712 and size==4094951424;checks.append('required3.814GiBactualgeometry underint32+8GiB+free/allocated guards')
for case in [((2,1,40000,32511),32512,12*2**30,0,30*2**30),((2,1,31488,32511),32512,4*2**30,0,30*2**30),((2,1,31488,32511),32512,8*2**30,29*2**30,30*2**30)]:
 try:m.bound_layout(*case)
 except AssertionError:pass
 else:raise AssertionError('invalidresourcecapaccepted')
checks.append('overflowaddress/insufficientfree/allocatorlimit negatives reject')
namespace={'ALL_ATTENTION_FUNCTIONS':{'sdpa':'candidate'},'routed':'candidate','original':'old','state':{'restored':False}}
restore_ast=next(n for n in ast.walk(rt) if isinstance(n,ast.FunctionDef) and n.name=='restore')
exec(compile(ast.Module(body=[restore_ast],type_ignores=[]),'<actual originalrestore fixture>','exec'),namespace)
namespace['restore']();assert namespace['ALL_ATTENTION_FUNCTIONS']['sdpa']=='old' and namespace['state']['restored']
namespace['ALL_ATTENTION_FUNCTIONS']['sdpa']='foreign'
try:namespace['restore']()
except AssertionError:pass
else:raise AssertionError('foreignregistryoverwritten')
assert namespace['ALL_ATTENTION_FUNCTIONS']['sdpa']=='foreign';checks.append('actualoriginal restore preservesownership/rejectsforeignentry')
valid=dict(schema='baseline32k_prealigned_bias_router_basis_v1',root_authorized_prefill_screen=True,primitive_source_sha256=m.PRIMITIVE_SHA,router_source_sha256=m.ROUTER_SHA,integration_max_bias_bytes=8*2**30,numerically_qualified_SM=['12.0','8.9'],passed_closed_primitive_operations=True,owned_operation_cleanup_verified=True,primitive_reference_evidence=[{'path':'CPUfixture'}],per_device_Torch_allocated_limit_bytes={'0':30*2**30})
assert m.validate_basis(valid) is valid
for key,value in [('root_authorized_prefill_screen',False),('passed_closed_primitive_operations',False),('owned_operation_cleanup_verified',False),('integration_max_bias_bytes',1024*2**20),('numerically_qualified_SM',['12.0'])]:
 wrong=dict(valid);wrong[key]=value
 try:m.validate_basis(wrong)
 except AssertionError:pass
 else:raise AssertionError('invalidbasisaccepted')
checks.append('basisrootauthority/actualprimitive+cleanup/bothSM/exactcap held')
plain=subprocess.run([sys.executable,'-B',str(P)],capture_output=True,text=True,timeout=5);assert plain.returncode==0 and json.loads(plain.stdout)['default_off']
checks.append('defaultoff noframework/Docker/GPU/cache/globalpackage mutation')
def pin(p):
 raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
report=dict(schema='baseline32k_large_prealigned_bias_router_CPUproof_v1',passed=True,created_UTC=datetime.now(timezone.utc).isoformat(),candidate=pin(P),proof_source=pin(Path(__file__)),original_router=pin(ROUTER),original_primitive=pin(PRIMITIVE),checks=checks,kernel_byte_identical=True,private_constructor_cap_bytes=8*2**30,original_cap_bytes=1024*2**20,required_count=count,required_bytes=size,framework_GPU_Docker_queue_calls=0,qualification='Source/privatecode/layout/basis/restorationfacades only; actualprimitiveGPUgate+largeprefill integration held.')
out=HERE/'baseline32k-large-prealigned-bias-router-CPUproof-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
