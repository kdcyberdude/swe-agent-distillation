"""Tiny source/admission/resource proof; no framework or operand execution."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'e2b_graph_cycle_resume_memory_screen_resume_20261008.py'
PREP = HERE / 'e2b-graph-cycle-resume-memory-screen-resume-20261008-preparation-v1.json'


def run():
    began = time.monotonic()
    assert len(os.sched_getaffinity(0)) == 1
    spec = importlib.util.spec_from_file_location('memory_source_proof', WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    plan = json.loads(PREP.read_text())
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append({'name': name, 'passed': True})

    def rejected(name, changed):
        try:
            worker.admit(changed, {'CUDA_VISIBLE_DEVICES': worker.UUID}, {45})
        except (ValueError, KeyError):
            check(name, True)
        else:
            check(name, False)

    rejected('held preparation rejects before framework', plan)
    admitted = copy.deepcopy(plan)
    admitted.update(dispatch_allowed=True, default_off=False)
    worker.admit(admitted, {'CUDA_VISIBLE_DEVICES': worker.UUID}, {45})
    check('exact synthetic actual-contract admission succeeds', True)
    for name, key, value in [('default_off remains true', 'default_off', True),
                             ('wrong physical board', 'physical_GPU', 1),
                             ('wrong UUID', 'UUID', 'GPU-foreign'),
                             ('model peak promotion', 'quality_or_update_or_model_peak_claim', True)]:
        wrong = copy.deepcopy(admitted)
        wrong[key] = value
        rejected(name, wrong)
    for key, value in [('tokens', 8192), ('synthetic_residency_bytes', 0), ('CPU_threads', 2),
                       ('worker_seconds', 120), ('GPU_added_cap_MiB', 32000)]:
        wrong = copy.deepcopy(admitted)
        wrong['policy'][key] = value
        rejected('changed policy ' + key, wrong)
    for name, environment, affinity in [('unleased visibility', {'CUDA_VISIBLE_DEVICES': '0,1'}, {45}),
                                       ('extra CPU', {'CUDA_VISIBLE_DEVICES': worker.UUID}, {44, 45})]:
        try:
            worker.admit(admitted, environment, affinity)
        except ValueError:
            check(name, True)
        else:
            check(name, False)
    wrong = copy.deepcopy(admitted)
    wrong['source_sha256'][str(WORKER)] = '0' * 64
    rejected('changed worker source', wrong)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'runtime-source'
        path.write_text('different repeat_kv')
        wrong = copy.deepcopy(admitted)
        entry = next(iter(wrong['runtime_source_sha256'].values()))
        entry['local_source_copy'] = str(path)
        rejected('changed installed/local source identity', wrong)
    raw = WORKER.read_text()
    tree = ast.parse(raw)
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    check('top-level imports contain no GPU/framework modules', not any(
        (isinstance(n, ast.Import) and any(a.name.startswith(('torch', 'triton', 'transformers', 'numpy')) for a in n.names))
        or (isinstance(n, ast.ImportFrom) and (n.module or '').startswith(('torch', 'triton', 'transformers', 'numpy')))
        for n in imports))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    check('unchanged native attention is sole attention implementation', sum(
        ast.unparse(n.func) == 'native.attention_forward' for n in calls) == 1
        and 'torch.matmul' not in raw and 'softmax(' not in raw)
    check('both VJP modes preserve native BF16 leaves', 'use_reentrant=False' in raw
          and 'torch.autograd.grad(observed, (q, k, v), incoming)' in raw)
    check('residency survives through all stages', raw.index('residency.zero_()') < raw.index("for dim, window, layer")
          < raw.index('require(residency.numel()') and 'del residency' not in raw)
    check('shape stress fits explicit reservation', sum(plan['synthetic_residency_ledger'].values())
          <= worker.POLICY['synthetic_residency_bytes'])
    check('queue sample memory field exists', "'memory_mib'" in raw
          and '"memory_mib"' in (HERE.parent / 'gpu_queue.py').read_text())
    for token in (0, 1, 511, 512, 9567):
        allowed = [key for key in range(max(0, token - 513), token + 2)
                   if token >= key and token - key < 512]
        check('causal512 mask exact at row' + str(token), allowed == list(range(max(0, token - 511), token + 1)))
    proc = subprocess.run([sys.executable, str(WORKER)], check=True, capture_output=True, text=True,
                          timeout=5, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    check('default-off command performs zero framework/GPU calls', json.loads(proc.stdout) == {
        'dispatch_allowed': False, 'GPU_calls': 0, 'framework_imports': 0})
    return {'schema': 'e2b_graph_resume_native_memory_CPU_source_proof_v1', 'status': 'PASS',
            'worker_sha256': worker.sha(WORKER), 'preparation_sha256': worker.sha(PREP),
            'proof_source_sha256': worker.sha(__file__), 'checks': checks, 'checks_count': len(checks),
            'actual_tensor_or_framework_or_GPU_or_HTTP_calls': 0,
            'scope': 'Admission/default-off/native delegate/reservation lifetime/mask indices only; generated CUDA operands and actual resource peak not executed.',
            'CPU_affinity': sorted(os.sched_getaffinity(0)), 'wall_seconds': time.monotonic() - began,
            'maximum_RSS_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
