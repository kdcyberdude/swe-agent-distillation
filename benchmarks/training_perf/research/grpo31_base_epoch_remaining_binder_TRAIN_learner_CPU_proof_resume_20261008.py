"""Passive original learner namespace/registry proof for the new TRAIN provenance."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from types import ModuleType

import grpo31_base_epoch_remaining_binder_TRAIN_learner_resume_20261008 as worker
import grpo31_base_epoch_remaining_binder_handoff_CPU_proof_resume_20261008 as helpers

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    began = time.monotonic(); os.sched_setaffinity(0, {46})
    resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3)); checks = []
    def check(name, value):
        if not value: raise AssertionError(name)
        checks.append({'name': name, 'PASS': True})
    passive = ModuleType('resum_grpo_training_native_value_v5')
    passive._BASE_CONTRACT = {'kind': 'resum_grpo_training_native_value_v5'}
    passive.CONTRACT = dict(passive._BASE_CONTRACT)
    native_names = ('native_surrogate_value', 'paper_segment_loss', 'backward_segment', 'guarded_optimizer_step', 'main')
    core_names = ('save_adapter', 'save_rank_state', 'restore_resume', 'adapter_checksum')
    native_source = ROOT / 'grpo_workstation_lab/adapters/resum_grpo_training_native_value_v1.py'
    core_source = ROOT / 'grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py'
    helpers.extracted(native_source, native_names, passive.__dict__)
    helpers.extracted(core_source, core_names, passive.__dict__)
    parent = next(node for node in ast.parse(core_source.read_text()).body if isinstance(node, ast.FunctionDef) and node.name == 'require_execution_admission')
    parent.name = '_parent_admission'
    for node in ast.walk(parent):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = {'recomputed_serial_learner_admissions_v1': 'resum_grpo_training_native_value_admissions_v5',
                'qat_recomputed_serial_update_v1_review': 'resum_grpo_training_native_value_v5_source_review'}.get(node.value, node.value)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[parent], type_ignores=[])), 'passive_original_parent', 'exec'), passive.__dict__)
    previous = sys.modules.get(passive.__name__); sys.modules[passive.__name__] = passive
    try:
        namespace = worker.prepared()
        for name in native_names + core_names:
            check('actual cloned original ' + name + ' code/defaults/closure', namespace[name].__code__ is passive.__dict__[name].__code__
                and namespace[name].__defaults__ == passive.__dict__[name].__defaults__
                and namespace[name].__kwdefaults__ == passive.__dict__[name].__kwdefaults__
                and namespace[name].__closure__ == passive.__dict__[name].__closure__)
        check('explicit TRAIN kind/task/actual epoch range', namespace['CONTRACT']['kind'] == worker.KIND
            and namespace['CONTRACT']['actual_policy_epoch_count_range'] == [1, 6]
            and namespace['CONTRACT']['independently_prescribed_TRAIN_instance_id'] == 'rich_3882'
            and 'per_attempt_epoch_count' not in namespace['CONTRACT'])
        check('separate CURRENT parser mapped into unchanged parser globals', namespace['verify_native_values'].__code__ is worker.prior.verify_native_values.__code__
            and namespace['verify_native_values'].__globals__ is namespace
            and namespace['handoff'].native_proof.__globals__['validate_group'] is namespace['handoff'].validate_group)
        constants = namespace['_parent_admission'].__code__.co_consts
        check('two independent TRAIN registry/review kinds', 'grpo31_TRAIN_stable_epoch_native_value_admissions_v1' in constants
            and 'grpo31_TRAIN_stable_epoch_native_value_source_review_v1' in constants
            and 'grpo31_BASE_epoch_native_value_admissions_v1' not in constants)
        check('original qualified arithmetic claims remain limited', namespace['CONTRACT']['SUMMARY_density_qualified'] is False
            and namespace['CONTRACT']['independent_full_policy_forward_qualified'] is False)
        check('source-only no framework imported', not any(name in sys.modules for name in ('torch', 'numpy', 'vllm', 'transformers', 'triton')))
    finally:
        if previous is None: sys.modules.pop(passive.__name__, None)
        else: sys.modules[passive.__name__] = previous
    result = {'schema': 'grpo31_TRAIN_stable_epoch_original_learner_namespace_CPU_proof_v1', 'status': 'PASS',
        'checks': checks, 'check_count': len(checks),
        'scope': 'Original code objects bound from source into a passive V5 namespace. No actual framework/update/backward/32768 fit/export/restore or quality qualification.',
        'actual_outcomes_read': False, 'GPU_HTTP_framework_Docker_optimizer_calls': 0,
        'worker': {'path': str(Path(worker.__file__).resolve()), 'sha256': hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest()},
        'proof_source': {'path': str(Path(__file__).resolve()), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'resources': {'affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'peak_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}}
    output = HERE / 'grpo31-base-remaining-independent-TRAIN-learner-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'check_count': len(checks), 'resources': result['resources']}, indent=2))


if __name__ == '__main__': main()
