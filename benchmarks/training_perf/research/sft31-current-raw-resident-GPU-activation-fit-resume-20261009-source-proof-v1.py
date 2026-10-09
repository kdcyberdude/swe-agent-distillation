"""Tiny source/in-memory admission proof; never reads arrays or dispatches."""
import ast
import copy
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
signal.alarm(90)
HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-raw-resident-GPU-activation-fit-resume-20261009-"
sys.path.insert(0, str(HERE))

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def inverse(changed, seams):
    for before, after in reversed(seams):
        assert changed.count(after) == 1
        changed = changed.replace(after, before, 1)
    return changed

def main():
    began = time.monotonic(); worker = load(HERE / (PREFIX + "entry-v1.py"), "private_fit_source_proof_worker")
    controller = load(HERE / (PREFIX + "controller-v1.py"), "private_fit_source_proof_controller")
    prep_bytes = worker.PREP.read_bytes(); prep = json.loads(prep_bytes)
    old_AP_bytes = worker.prior.AP.read_bytes(); old_AP = json.loads(old_AP_bytes)
    assert hashlib.sha256(old_AP_bytes).hexdigest() == prep["original6_AP"]["sha256"]
    source = Path(old_AP["selected_worker_snapshot"]).read_text()
    original_current = worker.prior.training_source(source, "candidate")
    candidate = worker.training_source(source, "candidate")
    assert inverse(candidate, worker.VALIDATION_SEAMS) == original_current
    restored = inverse(candidate, worker.VALIDATION_SEAMS)
    original = worker.prior.original
    for before, after in (
        (original.AFTER, original.AFTER + "\n        _raw_training_ready(policy)"),
        ("int(module.weight.requires_grad)", "int(_raw_frozen_weight_flag(module))"),
        ("            native_cache.enable_native_marlin_cpu_input_layout_cache()", "            _raw_enable_host_input_cache(native_cache)"),
        (original.BEFORE, original.AFTER),
    ):
        assert restored.count(after) == 1
        restored = restored.replace(after, before, 1)
    assert restored == source
    original_main = inspect.getsource(original.load_prior().main)
    routed_main = worker.route_main_source(original_main)
    assert inverse(routed_main, (("TimeoutError('Declared600s held raw-resident rank')", "TimeoutError('Declared120s whole GPU activation fit rank')"),
        ("    signal.alarm(600)\n", "    # Whole120s fit alarm was installed before admission; do not restart it.\n"))) == worker.prior.route_main_source(original_main)
    original_outer = inspect.getsource(original.run)
    assert inverse(worker.raw_outer_source(original_outer), (("'ENDPOINTS':{'control':6,'candidate':6}", "'ENDPOINTS':{'candidate':1}"),)) == worker.prior.raw_outer_source(original_outer)
    assert inverse(controller.controller_source(), controller.CONTROLLER_SEAMS) == controller.old.controller_source()
    assert 'torch.cuda.set_per_process_memory_fraction(cap/props.total_memory,rank)' in routed_main
    assert 'allocator_cap_bytes=cap' in routed_main and 'peak_reserved_bytes=' in routed_main
    assert 'torch' not in sys.modules
    # Actual new admission function; old archived source verification is deliberately
    # stubbed, not claimed revalidated. Root must run full actual admission itself.
    proof_path = str(HERE / (PREFIX + "source-proof-result-v1.json"))
    review_path = str(HERE / (PREFIX + "ephemeral-root-review-not-written.json"))
    proof_SHA, review_SHA = '1' * 64, '2' * 64
    root = {"path": review_path, "sha256": review_SHA, "fit_source_proof": {"path": proof_path, "sha256": proof_SHA}}
    plan = copy.deepcopy(prep); plan.update(default_off=False, dispatch_allowed=True, hold_reason="Ephemeral CPU proof only", root_source_admission=root)
    prep_SHA = hashlib.sha256(prep_bytes).hexdigest()
    plan['source_sha256'] = {**prep['source_sha256'], str(worker.PREP): prep_SHA, review_path:review_SHA, proof_path:proof_SHA}
    closed_ref = prep['base_training_prerequisite']; closed = json.loads(Path(closed_ref['path']).read_text())
    assert hashlib.sha256(Path(closed_ref['path']).read_bytes()).hexdigest() == closed_ref['sha256']
    records = {str(worker.PREP): prep, str(worker.AP): plan, proof_path:{'status':'PASS_PRIVATE_SOURCE_INVERSE_ADMISSION_DEFAULT_OFF'},closed_ref['path']:closed}
    digests = {**plan['source_sha256'], str(worker.prior.AP):prep['original6_AP']['sha256']}
    old_admissions = []
    worker.read = lambda path: records[str(path)]
    worker.sha = lambda path: digests[str(path)]
    worker.prior.admission = lambda path: (old_admissions.append(str(path)) or old_AP)
    assert worker.admission(worker.AP) == plan and old_admissions == [str(worker.prior.AP)]
    rejections = []
    for label, change in (
        ('CPU_storage_cannot_enter_GPU_fit', lambda p: p['worker_arguments_by_arm']['candidate'].__setitem__(p['worker_arguments_by_arm']['candidate'].index('--activation-storage')+1,'cpu')),
        ('No_six_update_fit_dispatch', lambda p: p.__setitem__('endpoint_updates',{'candidate':6})),
    ):
        bad = copy.deepcopy(plan); change(bad); records[str(worker.AP)] = bad
        try: worker.admission(worker.AP)
        except ValueError: rejections.append(label)
        else: raise AssertionError(label)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    defaults = {}
    for name in ('entry-v1.py','controller-v1.py'):
        result = subprocess.run([sys.executable,str(HERE/(PREFIX+name))], env=env, text=True, capture_output=True, timeout=10, check=True)
        defaults[name] = json.loads(result.stdout)
        assert defaults[name] == {'default_off':True,'framework_imports':0,'GPU_calls':0}
    out = {'status':'PASS_PRIVATE_SOURCE_INVERSE_ADMISSION_DEFAULT_OFF','schema':'raw_GPU_activation_fit_source_proof_v1','preparation_SHA256':prep_SHA,
        'entry_SHA256':hashlib.sha256((HERE/(PREFIX+'entry-v1.py')).read_bytes()).hexdigest(),'controller_SHA256':hashlib.sha256((HERE/(PREFIX+'controller-v1.py')).read_bytes()).hexdigest(),
        'entire_selected_training_source_inverse_to_original_bytes':True,'new_main_and_outer_delta_inverse_to_frozen_current_routes':True,'entire_controller_delta_inverse_to_frozen_current_controller':True,
        'candidate_executed_training_source_SHA256':hashlib.sha256(candidate.encode()).hexdigest(),'original_training_source_SHA256':hashlib.sha256(source.encode()).hexdigest(),
        'original_memory_fraction_and_peak_reserved_allocated_receipts_retained':True,'whole_worker_alarm_starts_before_admission_and_is_not_restarted':True,
        'actual_new_admission_called_with_ephemeral_plan':True,'old_AP_delegate_exact_path_called':True,'prior_archived_source_hash_closure_revalidated':False,
        'guard_rejections':rejections,'default_off_actual_invocations':defaults,'framework_imports':0,'GPU_calls':0,'payload_reads':0,'GPU_dispatches':0,
        'root_required':'Fresh full original/current/new source hashes and actual complete new AP admission before enqueue; the ephemeral source proof does not replace these.',
        'numerical_quality_performance_promotion':False,'CPU_resources':{'affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'AS_limit_bytes':512*2**20,'seconds':time.monotonic()-began}}
    path = HERE / (PREFIX + 'source-proof-result-v1.json')
    assert not path.exists(); path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seconds':out['CPU_resources']['seconds']}))

if __name__ == '__main__': main()
