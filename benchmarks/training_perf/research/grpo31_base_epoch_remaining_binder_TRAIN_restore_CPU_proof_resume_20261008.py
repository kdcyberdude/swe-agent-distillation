"""Passive source proof of the explicit TRAIN zero-step restore namespace."""
import ast
import copy
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import ModuleType

import grpo31_base_epoch_remaining_binder_TRAIN_restore_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_handoff_CPU_proof_resume_20261008 as helpers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    learner = ModuleType('resum_grpo_training_native_value_v5')
    learner._BASE_CONTRACT = {'kind': learner.__name__}
    learner.CONTRACT = dict(learner._BASE_CONTRACT)
    core = ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py'
    admission = next(node for node in ast.parse(core.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'require_execution_admission')
    admission.name = '_parent_admission'
    for node in ast.walk(admission):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = {'recomputed_serial_learner_admissions_v1': 'resum_grpo_training_native_value_admissions_v5',
                'qat_recomputed_serial_update_v1_review': 'resum_grpo_training_native_value_v5_source_review'}.get(node.value, node.value)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[admission], type_ignores=[])), 'passive_original_admission', 'exec'), learner.__dict__)
    restore = ModuleType('resum_native_K6_restore_only_v1')
    native_source = ROOT / 'grpo_workstation_lab/adapters/k6_restore_only_v1.py'
    helpers.extracted(native_source, ('require', 'checkpoint_identity', 'state_summary'), restore.__dict__)
    helpers.extracted(worker.prior.SOURCE, ('initial_native_audit', 'preflight'), restore.__dict__)
    helpers.extracted(ROOT / 'grpo_workstation_lab/adapters/k6_restore_only_v11.py', ('run',), restore.__dict__)
    restore.full_precision_bf16_reduction = nullcontext
    original_run = next(node for node in ast.parse(native_source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == 'run')
    original_run.name = '_bound_run'
    transform = next(node for node in ast.parse(worker.prior.SOURCE.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == 'FinalRestore')
    transformation = {'ast': ast, '_restore_changes': dict.fromkeys(('learner', 'frozen_before', 'frozen_after', 'scope'), 0)}
    exec(compile(ast.Module(body=[transform], type_ignores=[]), str(worker.prior.SOURCE), 'exec'), transformation)
    restore._restore_tree = ast.fix_missing_locations(transformation['FinalRestore']().visit(ast.Module(body=[original_run], type_ignores=[])))
    previous = {module.__name__: sys.modules.get(module.__name__) for module in (learner, restore)}
    for module in (learner, restore): sys.modules[module.__name__] = module
    try:
        original = worker.prior.prepared(); actual = worker.prepared()
        for name in ('run', 'checkpoint_identity', 'state_summary', 'initial_native_audit'):
            check('original ' + name + ' code/defaults/closure preserved', actual[name].__code__ is original[name].__code__
                and actual[name].__defaults__ == original[name].__defaults__
                and actual[name].__kwdefaults__ == original[name].__kwdefaults__
                and actual[name].__closure__ == original[name].__closure__
                and actual[name].__globals__ is actual)
        check('full original bound Adam/RNG/evaluate run unchanged', actual['_bound_run'].__code__.co_code == original['_bound_run'].__code__.co_code
            and actual['_bound_run'].__code__.co_consts == original['_bound_run'].__code__.co_consts
            and actual['_bound_run'].__code__.co_names == original['_bound_run'].__code__.co_names
            and actual['_bound_run'].__globals__ is actual)
        reverse = {'grpo31_TRAIN_stable_epoch_native_restore_parent_v1': 'grpo31_BASE_epoch_native_restore_parent_v1',
            'grpo31_TRAIN_stable_epoch_native_value_admissions_v1': 'grpo31_BASE_epoch_native_value_admissions_v1',
            'grpo31_TRAIN_stable_epoch_native_value_source_review_v1': 'grpo31_BASE_epoch_native_value_source_review_v1',
            worker.learning.KIND: worker.prior.learning.KIND}
        constants = actual['preflight'].__code__.co_consts
        check('exactly four explicit TRAIN preflight kind constants', all(constants.count(key) == 1 for key in reverse))
        inverse = actual['preflight'].__code__.replace(co_consts=tuple(reverse.get(value, value) if isinstance(value, str) else value for value in constants))
        check('entire original preflight inverse code exact', inverse.co_code == original['preflight'].__code__.co_code
            and inverse.co_consts == original['preflight'].__code__.co_consts and inverse.co_names == original['preflight'].__code__.co_names)
        check('TRAIN learner bound into actual run and preflight globals', actual['learner'] is actual['prepared_learner']
            and actual['learner'].CONTRACT['kind'] == worker.learning.KIND
            and actual['learner'].CONTRACT['actual_policy_epoch_count_range'] == [1, 6]
            and actual['SOURCE_RECORD'] == worker.learning.SOURCE_RECORD)
        calls = []
        class GateReached(Exception): pass
        def first_gate(path): calls.append(path); raise GateReached('original restore begins with unchanged preflight')
        actual['preflight'] = first_gate
        try: actual['run']('synthetic_source_only_manifest')
        except GateReached: pass
        check('actual original wrapper and bound run enter preflight before framework imports', calls == ['synthetic_source_only_manifest'])
        result = subprocess.run(['/usr/bin/python3', worker.__file__], capture_output=True, text=True, timeout=15)
        check('actual default-off CLI', result.returncode == 0 and json.loads(result.stdout)['dispatch_ready'] is False)
        rejected = subprocess.run(['/usr/bin/python3', worker.__file__, '--run'], capture_output=True, text=True, timeout=15)
        check('source-only CLI rejects dispatch', rejected.returncode == 2)
        check('all framework modules absent', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')))
    finally:
        for name, module in previous.items():
            if module is None: sys.modules.pop(name, None)
            else: sys.modules[name] = module
    value = {'schema': 'grpo31_TRAIN_stable_epoch_original_restore_namespace_CPU_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks),
        'scope': 'Passive original restore and V5 source namespaces. Entire first-update preflight inverse code and original zero-step Adam/RNG/evaluate bodies preserved; no real update artifact or tensor restoration performed.',
        'actual_outcomes_read': False, 'GPU_HTTP_framework_Docker_optimizer_calls': 0,
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-independent-TRAIN-restore-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'check_count': len(checks), 'resources': value['resources']}, indent=2))


if __name__ == '__main__': main()
