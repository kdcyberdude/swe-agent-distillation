"""CPU-only exact render/inert bridge proof; never invokes native worker."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types

HERE=Path(__file__).parent
WORKER=HERE/'baseline32k-large-first-prefill-witness-worker-v1.py'
OUTPUT=HERE/'baseline32k-large-first-prefill-witness-CPUproof-v1.json'
sys.path.insert(0,str(HERE/'rl32k_baseline_audit_20261012'))
spec=importlib.util.spec_from_file_location('prefill_leaf',WORKER)
leaf=importlib.util.module_from_spec(spec);spec.loader.exec_module(leaf)
checks=[]
def check(name, condition):
    assert condition,name
    checks.append(name)
raw=WORKER.read_bytes();tree=ast.parse(raw)
check('no_framework_imports',not any(isinstance(n,(ast.Import,ast.ImportFrom)) and ('torch' in ast.unparse(n) or 'triton' in ast.unparse(n)) for n in ast.walk(tree)))
observer=leaf.original();native,path,prior=observer.render_worker()
check('actual_pinned_native_render',hashlib.sha256(native.encode()).hexdigest()==leaf.NATIVE_RENDER_SHA)
changed,changed_path,changes=leaf.render_worker()
check('same_control_path_and_prior_changes',changed_path==path and changes[:-3]==prior)
inverse=changed
for before,after in reversed(leaf.PAIRS):
    assert inverse.count(after)==1;inverse=inverse.replace(after,before,1)
check('whole_actual_source_inverse',inverse==native)
compile(changed,'<actual rendered first prefill candidate>','exec',dont_inherit=True)
check('actual_render_compile',True)
check('install_after_native_router_before_train_and_restore_before_router',changed.index('restore_attention=install_gemma512_router')<changed.index('restore_prefill_memory=install_prefill_memory')<changed.index('train_result=trainer.train()') and changed.index('if restore_prefill_memory is not None:restore_prefill_memory()')<changed.index('if restore_attention is not None:restore_attention()'))
check('only_three_metadata_changes',len(changes)==len(prior)+3 and leaf.PAIRS==json.loads((HERE/'baseline32k-large-first-prefill-memory-witness-PREP-v1.json').read_text())['proposed_consumer_delta']['pairs'])
check('all_non_run_function_ASTs_unchanged',[(n.name,ast.dump(n,include_attributes=False)) for n in ast.parse(native).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='run']==[(n.name,ast.dump(n,include_attributes=False)) for n in ast.parse(changed).body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name!='run'])
# Execute the exact observer.worker code through an inert foreign-worker facade.
sentinel=object();render_calls=[];clones=[]
def inert_foreign_worker():return render_worker()
def original_render():return 'unchanged'
render_worker=original_render
old_leaf_original,old_leaf_render,old_leaf_types=leaf.original,leaf.render_worker,leaf.types
old_observer_original=observer.original
leaf.original=lambda:observer
observer.original=lambda:types.SimpleNamespace(worker=inert_foreign_worker)
def fake_render():render_calls.append('render');return sentinel
leaf.render_worker=fake_render
real_function_type=types.FunctionType
def record_clone(code,globals_map,name,defaults,closure):
    clones.append((code,globals_map));return real_function_type(code,globals_map,name,defaults,closure)
leaf.types=types.SimpleNamespace(FunctionType=record_clone)
try:
    result=leaf.worker()
    check('inert_actual_observer_code_delegates_private_renderer',result is sentinel and render_calls==['render'] and clones[0][0] is observer.worker.__code__)
    check('original_observer_and_foreign_globals_unchanged',observer.worker.__globals__['render_worker'] is observer.render_worker and inert_foreign_worker.__globals__['render_worker'] is original_render)
finally:
    leaf.original,leaf.render_worker,leaf.types=old_leaf_original,old_leaf_render,old_leaf_types
    observer.original=old_observer_original
with tempfile.TemporaryDirectory() as directory:
    bad=Path(directory)/'bad.py';bad.write_text('raise RuntimeError("must never import")')
    old_observer_mount=leaf.OBSERVER_MOUNT;leaf.OBSERVER_MOUNT=bad
    try:
        try:leaf.original()
        except AssertionError:check('bad_observer_hash_rejected_before_import',True)
        else:raise AssertionError('bad observer accepted')
    finally:leaf.OBSERVER_MOUNT=old_observer_mount
    old_witness_mount=leaf.WITNESS_MOUNT;leaf.WITNESS_MOUNT=bad
    try:
        try:leaf.render_worker()
        except AssertionError:check('bad_witness_hash_rejected_before_render',True)
        else:raise AssertionError('bad witness accepted')
    finally:leaf.WITNESS_MOUNT=old_witness_mount
    old_sha=leaf.NATIVE_RENDER_SHA;leaf.NATIVE_RENDER_SHA='0'*64
    try:
        try:leaf.render_worker()
        except AssertionError:check('wrong_native_render_hash_rejected',True)
        else:raise AssertionError('wrong native render accepted')
    finally:leaf.NATIVE_RENDER_SHA=old_sha
    before=';measurement_observer=None;restore_attention=None'
    check('missing_or_duplicate_source_pair_rejected_by_exact_count',native.count(before)==1 and (native+before).count(before)==2 and native.replace(before,'',1).count(before)==0)
for args,expected in [([],0),(['--run'],2),(['--inside','--unknown'],2)]:
    result=subprocess.run([sys.executable,'-B',str(WORKER),*args],capture_output=True,text=True,timeout=5)
    check('CLI_defaultoff_or_invalid_'+str(args),result.returncode==expected)
    if not args:check('CLI_reports_no_GPU',json.loads(result.stdout)['GPU_framework_Docker_calls']==0)
output=dict(schema='baseline32k_first_prefill_worker_CPUproof_v1',passed=True,checks=checks,
    worker_sha256=hashlib.sha256(raw).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    native_rendered_source_sha256=hashlib.sha256(native.encode()).hexdigest(),candidate_rendered_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),
    source_pairs=leaf.PAIRS,no_framework_import=True,no_native_worker_invocation=True,no_GPU_Docker_queue_calls=True,
    scope='Actual retained render plus inert worker-code delegation and file SHA guards; native CUDA/compiled coverage/fit/numerics unknown')
OUTPUT.write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(checks),worker_sha256=output['worker_sha256'],rendered_sha256=output['candidate_rendered_source_sha256'])))
