"""CPU-only SM89/GPU4 identity and mismatch proof; no framework import."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

H=Path(__file__).parent
WORKER=H/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-worker-v1.py'
OLD=H/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py'
CONTROLLER=H/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-controller-v1.py'
OLD_CONTROLLER=H/'baseline32k-D512-online-GQA-prefill-long-shape-controller-v1.py'
OUT=H/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-CPUproof-v1.json'
WPAIRS=[("UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'", "UUID='GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c'"), ("args.expected_sm=='12.0'", "args.expected_sm=='8.9'"), ('torch.cuda.get_device_capability()==(12,0)', 'torch.cuda.get_device_capability()==(8,9)'), ('SM=[12,0]', 'SM=[8,9]'), ("choices=['12.0']", "choices=['8.9']")]
CPAIRS=[("WORKER = HERE/'baseline32k-D512-online-GQA-prefill-long-shape-worker-v1.py'", "WORKER = HERE/'baseline32k-D512-online-GQA-prefill-long-shape-GPU4-worker-v1.py'"), ("queued['max_gpu_memory_mib'] == {'0': 12288}", "queued['max_gpu_memory_mib'] == {'4': 12288}"), ("admission['GPU_index'] == 0 and admission['GPU_UUID'] == 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4' and admission['expected_sm'] == '12.0'", "admission['GPU_index'] == 4 and admission['GPU_UUID'] == 'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c' and admission['expected_sm'] == '8.9'")]
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def pin(p):
    raw=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def reject(name,fn):
    try:fn()
    except AssertionError:check(name,True)
    else:raise AssertionError(name)
for new,old,pairs in [(WORKER,OLD,WPAIRS),(CONTROLLER,OLD_CONTROLLER,CPAIRS)]:
    s=new.read_text();compile(s,str(new),'exec');inverse=s
    for before,after in reversed(pairs):check('unique_delta_'+new.name+'_'+str(pairs.index((before,after))),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
    check('whole_identity_only_inverse_'+new.name,inverse==old.read_text())
ws=WORKER.read_text();wtree=ast.parse(ws);ctree=ast.parse(CONTROLLER.read_text())
spec=importlib.util.spec_from_file_location('SM120_long_core_only',WORKER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
check('no_framework_CPU_import','torch' not in sys.modules)
check('math_shape_limits_unchanged',(m.B,m.Q,m.K,m.H,m.HK,m.D,m.LIMIT_SECONDS,m.MAX_GPU_BYTES,m.MAX_OUTPUT_BYTES)==(2,31488,32511,32,4,512,120,10*2**30,32*2**20))
run=next(n for n in wtree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
assertions=[n for n in ast.walk(run) if isinstance(n,ast.Assert)]
identity=next(n for n in assertions if 'args.expected_uuid' in ast.unparse(n.test))
capability=next(n for n in assertions if 'torch.cuda.get_device_capability' in ast.unparse(n.test))
normalize=next(n for n in assertions if 'prop.uuid' in ast.unparse(n.test))
namespace=dict(args=types.SimpleNamespace(expected_uuid=m.UUID,expected_sm='8.9'),UUID=m.UUID,os=types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':m.UUID}),torch=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda:1,get_device_capability=lambda:(8,9))),prop=types.SimpleNamespace(uuid=m.UUID.removeprefix('GPU-')))
def execute(n):exec(compile(ast.Module(body=[n],type_ignores=[]),'<actual native device guard>','exec'),namespace)
for n in [identity,capability,normalize]:execute(n)
check('actual_expected_UUID_SM89_normalized_guard_pass',True)
namespace['args'].expected_sm='12.0';reject('reject_SM120_CLI',lambda:execute(identity));namespace['args'].expected_sm='8.9'
namespace['args'].expected_uuid='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4';reject('reject_GPU0_UUID_CLI',lambda:execute(identity));namespace['args'].expected_uuid=m.UUID
namespace['os'].environ['CUDA_VISIBLE_DEVICES']='GPU-WRONG';reject('reject_actual_visible_UUID_mismatch',lambda:execute(identity));namespace['os'].environ['CUDA_VISIBLE_DEVICES']=m.UUID
namespace['torch'].cuda.get_device_capability=lambda:(12,0);reject('reject_actual_SM120',lambda:execute(capability));namespace['torch'].cuda.get_device_capability=lambda:(8,9)
namespace['torch'].cuda.device_count=lambda:2;reject('reject_two_visible_devices',lambda:execute(capability));namespace['torch'].cuda.device_count=lambda:1
namespace['prop'].uuid='GPU-WRONG';reject('reject_actual_property_UUID',lambda:execute(normalize))
crun=next(n for n in ctree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
identity=next(n for n in ast.walk(crun) if isinstance(n,ast.Assert) and 'admission[\'GPU_index\']' in ast.unparse(n.test))
namespace=dict(admission=dict(GPU_index=4,GPU_UUID=m.UUID,expected_sm='8.9'));execute(identity);check('actual_parent_GPU4_contract',True)
for key,value in [('GPU_index',0),('GPU_UUID','GPU-WRONG'),('expected_sm','12.0')]:
    original=namespace['admission'][key];namespace['admission'][key]=value;reject('parent_reject_'+key,lambda:execute(identity));namespace['admission'][key]=original
assignment=next(n for n in ast.walk(crun) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
values=dict(owner='CPU_ONLY',uuid=m.UUID,runtime=types.SimpleNamespace(SNAPSHOT=Path('/READONLY')),durable=Path('/OWNED'),WORKER=WORKER,CANDIDATE=H/'baseline32k-D512-online-GQA-prefill-candidate-v2.py',SHORT_WORKER=H/'baseline32k-D512-online-GQA-prefill-operation-worker-v2.py',SHORT_BASIS=H.parents[2]/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-D512-online-GQA-prefill-operation-GPU0-v2/worker/probe/result.json',IMAGE='sha256:fixture',admission={'expected_sm':'8.9'},os=types.SimpleNamespace(sched_getaffinity=lambda _: {4,5},getgid=lambda:1000))
argv=eval(compile(ast.Expression(assignment.value),'<actual GPU4 command>','eval'),values)
check('actual_worker_argv_SM89',argv[argv.index('/input/probe.py')+1:]==['--run','--output','/output/probe','--expected-uuid',m.UUID,'--expected-sm','8.9'])
check('actual_GPU4_boardcap12GiB',"queued['max_gpu_memory_mib'] == {'4': 12288}" in CONTROLLER.read_text())
for path in (WORKER,CONTROLLER):
    actual=subprocess.run([sys.executable,'-B',str(path)],text=True,capture_output=True,check=True)
    check('default_off_'+path.name,json.loads(actual.stdout)['default_off'] is True)
p1=H/'baseline32k-D512-online-GQA-prefill-long-shape-CPUproof-v1.json';p2=H/'baseline32k-D512-online-GQA-prefill-closed-readout-v2.json'
check('reused_long_CPU_oracle_and_sourceproof',json.loads(p1.read_text())['passed'] and json.loads(p1.read_text())['CUDA_initialized'] is False)
check('paid_SM120_short_source_accuracy_not_SM89qualification',json.loads(p2.read_text())['actor_closed_passed'] and json.loads(p2.read_text())['architecture']['SM']==[12,0])
result=dict(schema='baseline32k_D512_online_GQA_prefill_long_shape_GPU4_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),worker_source_pairs=WPAIRS,controller_source_pairs=CPAIRS,source_pins=[pin(p) for p in [WORKER,OLD,CONTROLLER,OLD_CONTROLLER,Path(__file__),p1,p2]],actual_GPU_qualification=None,scope='Identity-only SM89/GPU4 derivative; long GPU-generated payloads regenerated perarch with same seed/contract, no stored fullarrays or crossarch input-identity claim. Actual SM89 long selectedrows/capacity held; origin shortqualification is SM120.')
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
