"""Read-only CPU facade/inverse review of the already prepared v4 observer; no Docker/test run."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

H=Path(__file__).parent;F=H/'rl32k_baseline_audit_20261012'
RENDERER=H/'baseline32k-large-native-calibration-device-guard-renderer-v1.py'
OUT=H/'baseline32k-large-native-calibration-device-guard-CPUproof-v1.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def rejects(name,fn):
    try:fn()
    except AssertionError:check(name,True)
    else:raise AssertionError(name)
def pin(p):
    raw=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
spec=importlib.util.spec_from_file_location('private_root_reuse_renderer',RENDERER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
prior_path=list(sys.path);source,path,changes=m.render_worker('large');check('reuse_restores_sys_path',sys.path==prior_path)
check('source_only_no_framework_import','torch' not in sys.modules and 'triton' not in sys.modules)
failed=json.loads((H/'baseline32k-large-native-calibration-first-learner-guard-audit-v3.json').read_text())
check('render_failed_control_matches_actual_receipt',m.FAILED_RENDERED_SHA==failed['actual_failure']['actual_reference_rendered_sha256'])
# Retrieve actual existing four pairs from source AST only, no foreign files changed.
tree=ast.parse(m.ORIGIN.read_text());assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PAIRS' for t in n.targets));pairs=ast.literal_eval(assignment.value)
inverse=source
for before,after in reversed(pairs):check('unique_existing_observer_pair_'+str(pairs.index((before,after))),inverse.count(after)==1);inverse=inverse.replace(after,before,1)
check('full_exact_render_inverse_to_failed7cca',hashlib.sha256(inverse.encode()).hexdigest()==m.FAILED_RENDERED_SHA)
newtree,oldtree=ast.parse(source),ast.parse(inverse)
changed=[name for name in {n.name for n in newtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    if ast.dump(next(n for n in newtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name),include_attributes=False)!=ast.dump(next(n for n in oldtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name),include_attributes=False)]
check('only_install_gradient_audit_AST_changes',changed==['install_gradient_audit'])
function=next(n for n in newtree.body if isinstance(n,ast.FunctionDef) and n.name=='install_gradient_audit')
oldfunction=next(n for n in oldtree.body if isinstance(n,ast.FunctionDef) and n.name=='install_gradient_audit')
# Reuse the exact source-backed foreign test's metadata facades without importing
# its writer or executing its Docker-bearing run function.
test=F/'test_large_calibration_gradient_v4.py';testtree=ast.parse(test.read_text());names={'Device','Tensor','Gemma4TextDecoderLayer','Model','fake_isfinite'}
helpers=[n for n in testtree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
namespace=dict(SimpleNamespace=SimpleNamespace,UUIDS=['GPU'+str(i) for i in range(6)])
exec(compile(ast.Module(body=helpers,type_ignores=[]),'<exact existing metadata fixtures>','exec'),namespace)
TORCH=SimpleNamespace(Tensor=namespace['Tensor'],isfinite=namespace['fake_isfinite']);namespace['TORCH']=TORCH
exec(compile(ast.Module(body=[function],type_ignores=[]),'<actual existing observer>','exec'),namespace)
actual=namespace['install_gradient_audit'];oldns=dict(namespace);exec(compile(ast.Module(body=[oldfunction],type_ignores=[]),'<retained failing observer>','exec'),oldns)
def result_for(resident):
    return dict(placement_audits=[dict(label='after_load_and_LoRA',tied_embedding_head=True,admitted_CUDA_indices=list(range(6)),actual_parameter_CUDA_indices=list(resident),used_parameter_CUDA_indices=list(resident))])
Model,Tensor=namespace['Model'],namespace['Tensor'];original=Model(range(5));oldns['install_gradient_audit'](original,TORCH,{})
for index in range(3):original.layers[index].callbacks[0](original.layers[index],(Tensor(index),),{})
rejects('retain_original_fourth_device_failure',lambda:original.layers[3].callbacks[0](original.layers[3],(Tensor(3),),{}))
fixtures=[]
for count in (5,6):
    model=Model(range(count));observed=result_for(range(count));handles=actual(model,TORCH,observed);inputs=[]
    check('no_input_or_parameter_hooks_disabled_'+str(count),len(handles)==2*count and all(len(p.callbacks)==1 for p in model.params))
    for index,layer in enumerate(model.layers):
        value=Tensor(index);layer.callbacks[0](layer,(value,),{});inputs.append(value)
        check('one_input_hook_'+str((count,index)),len(value.callbacks)==1)
        repeated=Tensor(index);layer.callbacks[0](layer,(repeated,),{})
        check('reentrant_repeat_no_duplicate_'+str((count,index)),len(repeated.callbacks)==0)
    check('all_admitted_used_devices_observed_'+str(count),observed['gradient_audit']['decoder_input_observed_CUDA_indices']==list(range(count)))
    for index,kind in [(None,'cpu'),(-1,'cuda'),(6,'cuda')]:
        value=Tensor(index,kind=kind)
        rejects('reject_CPU_negative_or_unadmitted_'+str((count,index,kind)),lambda:model.layers[0].callbacks[0](model.layers[0],(value,),{}))
        check('invalid_input_no_hook_registered_'+str((count,index,kind)),not value.callbacks)
    nongrad=Tensor(0);nongrad.requires_grad=False;model.layers[0].callbacks[0](model.layers[0],(nongrad,),{});check('non_requiresgrad_no_hook_'+str(count),not nongrad.callbacks)
    model.layers[0].callbacks[0](model.layers[0],('nonTensor',),{});check('nonTensor_ignored_'+str(count),True)
    # Every later gradient still executes finite and L2 checks; metadata remains bounded64.
    callback=model.params[0].callbacks[0]
    for i in range(70):
        gradient=Tensor(0);check('gradient_identity_and_finite_norm_'+str((count,i)),callback(gradient) is gradient and gradient.finite_checks==gradient.norm_checks==1)
    rows=observed['gradient_audit'];check('64_retained_rows_but_all70_checked_'+str(count),len(rows['LoRA_parameter_gradients'])==64 and rows['total_observations']['LoRA_parameter_gradients']==70 and rows['metadata_rows_omitted']['LoRA_parameter_gradients']==6)
    rejects('later_nonfinite_gradient_rejected_'+str(count),lambda:callback(Tensor(0,finite=False)))
    rejects('empty_gradient_rejected_'+str(count),lambda:callback(Tensor(0,empty=True)))
    fixtures.append(dict(resident_device_count=count,input_hooks=len(inputs),retained_metadata_rows=64,all70_gradients_checked=True,nonfinite_after64_rejected=True))
check('derived_count_bound_noTorchsync',"admitted==set(range(len(UUIDS)))" in source and 'resident<=admitted' in source and "value.device.index in resident" in source)
check('gradient_CUDA_nonempty_finite_guards_preserved',"value.device.type=='cuda' and value.device.index in resident and value.numel()>0" in source and "assert row['finite']" in source)
check('native_noGrad_context_not_rejected','is_grad_enabled' not in ast.unparse(function))
previousproof=F/'CPUproof_large_calibration_gradient_v4.json';pr=json.loads(previousproof.read_text());check('existing_CPU_proof_all_declared_source_hashes_match',pr['passed'] and all(pin(Path(p))['sha256']==sha for p,sha in pr['source_sha256'].items()))
stdout=subprocess.run([sys.executable,'-B',str(RENDERER)],text=True,capture_output=True,check=True).stdout;check('reuse_bridge_default_off',json.loads(stdout)['default_off'] is True)
r=dict(schema='baseline32k_large_native_calibration_device_guard_CPUproof_v1',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),existing_renderer_reused=True,exact_existing_four_observer_pairs=pairs,old_actual_rendered_sha256=m.FAILED_RENDERED_SHA,new_existing_rendered_sha256=hashlib.sha256(source.encode()).hexdigest(),only_AST_function_changed=changed,facade_fixtures=fixtures,original_failure_reproduced=True,source_pins=[pin(p) for p in [RENDERER,m.ORIGIN,test,previousproof,Path(__file__),H/'baseline32k-large-native-calibration-first-learner-guard-audit-v3.json']],GPU_Docker_queue_AP_calls=0,qualification='Source/metadata/control-flow only; actual native learner/backward/fit/quality/MFU held',scope_delta_note='Existing four-pair v4 also turns the65th finite observation abort into bounded first64 metadata retention with exact counters; every gradient still checked. Broader than one literal-count substitution, explicitly for root review.')
OUT.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
