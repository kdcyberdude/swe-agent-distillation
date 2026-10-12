"""Stdlib source/private-controller routing; no actual Docker/GPU/queue calls."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

HERE=Path(__file__).resolve().parent;F=HERE/'rl32k_baseline_audit_20261012'
CONTROLLER=HERE/'baseline32k-large-native-placement-observer-controller-v1.py'
CANDIDATE=HERE/'baseline32k-large-native-placement-observer-candidate-v1.py'
sys.path.insert(0,str(F))
def load(p,name):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
c=load(CONTROLLER,'root_private_observer_controller');candidate=load(CANDIDATE,'observer_candidate_CPU')
from keeper_controller_support_v2 import execute,render
from large_kernel_support_v7 import render_worker as native_render_worker
checks=[];assert execute.__code__.co_freevars==();checks.append('actualexecute has nofreevars')
original_label=execute.__globals__['label'];original_render=execute.__globals__['render'];original_globals_id=id(execute.__globals__)
plain=subprocess.run([sys.executable,'-B',str(CONTROLLER)],capture_output=True,text=True,timeout=5)
assert plain.returncode==0 and json.loads(plain.stdout)==dict(default_off=True,GPU_Docker_calls=0);checks.append('defaultoff noGPU_Docker')
captures=[]
def factory(code,globals_copy,name,defaults,closure):
 assert code is execute.__code__ and closure==execute.__closure__ and globals_copy is not execute.__globals__
 assert set(globals_copy)==set(execute.__globals__)
 assert all(globals_copy[k] is v for k,v in execute.__globals__.items() if k!='label')
 assert globals_copy['label']('large','pilot')=='rl32k-longbench-large-placement-pilot-v1'
 for pair in [('large','sustained900'),('native-small','pilot')]:
  try:globals_copy['label'](*pair)
  except AssertionError:pass
  else:raise AssertionError('Unexpectedlabelscope')
 captures.append(dict(privateglobal=True,unchangedcode=True,onlylabelchanged=True))
 # Exercise actualexecute ingress/plan checks with inert compiled run() only;
 # actual Docker lifecycle is deliberately notexecuted.
 private=dict(globals_copy);private['render']=lambda size,admission:('def run(output):\n    return 73\n',Path('/CPU/control.py'))
 return types.FunctionType(code,private,name,defaults,closure)
c.types=types.SimpleNamespace(FunctionType=factory)
with tempfile.TemporaryDirectory(prefix='native-placement-controller-CPU-') as directory:
 ap=Path(directory)/'new-root-admission.json';plan=json.loads((F/'large_pilot_PREP_keeper_v2.json').read_text());plan['queue_label']=c.LABEL
 ap.write_text(json.dumps(plan))
 source,control=render('large',ap);compile(source,'<actual full controller render>','exec')
 assert str(ap.resolve()) in source;checks.append('actualrender temporarynewAP fullcontroller compiles')
 assert c.run(Path(directory)/'worker',ap)==73;checks.append('actualprivateexecute accepts unique pilotlabel andpreserves plan/keeper/budget guards')
 source0,control0,changes0=native_render_worker()
 source1,control1,changes1=candidate.render_worker()
 assert control0==control1 and len(changes1)==len(changes0)+3
 f0={x.name:ast.dump(x,include_attributes=False) for x in ast.parse(source0).body if isinstance(x,ast.FunctionDef)}
 f1={x.name:ast.dump(x,include_attributes=False) for x in ast.parse(source1).body if isinstance(x,ast.FunctionDef)}
 assert [x for x in f0 if f0[x]!=f1[x]]==['placement_audit'];checks.append('actualbothrenderstages onlyplacementobserver ASTchanges')
 for before,after in reversed(candidate.PAIRS):source1=source1.replace(after,before,1)
 assert source1==source0;checks.append('candidateobserver fullsourceinverse exact')
 for name in ('gpu_setup','packed_audit','bind_computational_guards','run','synchronize_devices'):
  assert f0[name]==f1[name];checks.append('unchanged_'+name+'_AST')
 assert "'Optimizer tensor offload '+key" in source1 and "'NonCUDA weight '+name" in source1 and "'Unqualified nonCUDA buffer '+name" in source1;checks.append('optimizer CUDAresidency guards preserved')
assert execute.__globals__['label'] is original_label and execute.__globals__['render'] is original_render and id(execute.__globals__)==original_globals_id;checks.append('foreignexecute globals unchanged')
assert len(captures)==1 and captures[0]['onlylabelchanged'];checks.append('privateglobals changedonlylabel')
def pin(p):
 raw=p.read_bytes();return dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
report=dict(schema='baseline32k_large_native_placement_controller_CPUproof_v1',passed=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,controller=pin(CONTROLLER),candidate=pin(CANDIDATE),proof_source=pin(Path(__file__)),foreign_execute_source=pin(F/'keeper_controller_support_v2.py'),captures=captures,framework_GPU_Docker_queue_calls=0,scope='Source/CPUprivateglobals/ingress/mockrun only; noactualGPUmodel/cleanup/numericalqualification.')
out=HERE/'baseline32k-large-native-placement-observer-controller-CPUproof-v1.json';assert not out.exists();out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(pin(out)))
