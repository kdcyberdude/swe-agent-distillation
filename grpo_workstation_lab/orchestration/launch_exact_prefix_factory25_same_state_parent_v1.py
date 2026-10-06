"""Existing root-owned prefix admission, bounded baseline then prefix comparison."""
from types import FunctionType

import launch_exact_prefix_factory25_zero_step_parent_v1 as _same_state_parent_template_v1

for name, value in _same_state_parent_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _same_state_parent_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _same_state_parent_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

WORKER = G / 'adapters/exact_prefix_factory25_same_state_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_exact_prefix_factory25_same_state_parent_v1_CPU_candidate.json'
MATH_AUDIT = G / 'reports/exact_prefix_factory25_same_state_objective_source_audit_v1.json'
_existing_source_pins = source_pins


def source_pins():
    pins = _existing_source_pins()
    for path in (MATH_AUDIT, G / 'tests/test_exact_prefix_factory25_same_state_comparison_v1.py'):
        pins[str(path.relative_to(R))] = p.sha(path)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    manifest.update(comparison_branches=['baseline', 'prefix'], checkpoint_loads=1,
        gradient_comparison='named_unclipped_gradients_no_new_tolerance')
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import exact_prefix_factory25_same_state_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'effective_V4_baseline_prefix_same_state_CPU_preflight_pass',
 'CUDA_initialized':False,'optimizer_steps':0,'production_admission':False,'checkpoint_loads':1,
 'comparison_branches':['baseline','prefix']}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code,
        str(G / 'adapters'), str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Actual same-state comparison CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


if __name__ == '__main__':
    main()
