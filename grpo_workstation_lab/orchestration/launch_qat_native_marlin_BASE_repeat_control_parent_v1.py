"""ROOT-only six-call baseline repeat/cache control; no production qualification."""
import ast
import inspect
from types import FunctionType

import launch_qat_native_marlin_BASE_partial_parent_v1 as _control_parent_template_v1

for name, value in _control_parent_template_v1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _control_parent_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _control_parent_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; globals()[name] = function

WORKER = G / 'adapters/qat_native_marlin_BASE_repeat_control_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_qat_native_marlin_BASE_repeat_control_parent_v1_CPU_candidate.json'
AUDIT = G / 'reports/qat_native_marlin_BASE_repeat_control_source_audit_v1.json'
PRIOR = G / 'experiments/RESUMBASECACHEPARTIAL1/rank_0_result.json'
PRIOR_SHA = '6b5aa81c5bb0be1893d40b705c0f34745f84ecc9bd3e8dce7dd33fb153ff34e4'

_source_pins = source_pins


def source_pins():
    pins = _source_pins()
    for path in (G / 'tests/test_qat_native_marlin_BASE_repeat_control_v1.py', PRIOR,
        _control_parent_template_v1.AUDIT,
        G / 'reports/actual_kv_accumulator_determinism2053_GPU_control_v1.json',
        G / 'reports/native_cache_gradient_cause_CPU_inspection_v1.json'):
        pins[str(path.relative_to(R))] = p.sha(path)
    c.require(p.sha(PRIOR) == PRIOR_SHA, 'Exact preserved prior unequal-gradient result required')
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import qat_native_marlin_BASE_repeat_control_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
_,_,inputs=worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'BASE_repeat_control_actual_input_CPU_preflight_pass','CUDA_initialized':False,
 'original_group_calls':inputs['plan']['original_calls'],'selected_original_calls':6,
 'comparison_branches':manifest['comparison_branches'],
 'control_deterministic_algorithms':manifest['control_deterministic_algorithms'],
 'optimizer_steps':0,'exports':0,'input_consumption':False,'checkpoint_consumption':False,
 'complete_group_backward':False,'complete_cycle_verified':False,'full_K6_speed_qualification':False}))
"""
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    if manifest['control_deterministic_algorithms']: env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800, env=env)
    c.require(result.returncode == 0, 'Actual BASE repeat-control CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


_build_tree = ast.parse(inspect.getsource(_control_parent_template_v1.build))
_changes = {'namespace': 0, 'kind': 0, 'mode': 0, 'branches': 0, 'manifest': 0}


class ControlParent(ast.NodeTransformer):
    def visit_Constant(self, node):
        mapping = {r'RESUMBASECACHE[A-Z0-9]{1,48}': (r'RESUMBASECACHEREPEAT[A-Z0-9]{1,32}', 'namespace'),
            'qat_native_marlin_BASE_partial_parent_v1': ('qat_native_marlin_BASE_repeat_control_parent_v1', 'kind'),
            'historical_initial_BASE_group1_partial_zero_step': ('historical_initial_BASE_group1_partial_repeat_control', 'mode')}
        if isinstance(node.value, str) and node.value in mapping:
            node.value, label = mapping[node.value]; _changes[label] += 1
        elif node.value == '--master-port=29801': node.value = '--master-port=29803'
        elif type(node.value) is int and node.value == 29801: node.value = 29803
        return node

    def visit_List(self, node):
        if ast.unparse(node) == "['baseline', 'whole_cpu_cache']":
            _changes['branches'] += 1
            node.elts = [ast.Constant(name) for name in ('baseline0', 'baseline1', 'whole_cpu_cache')]
        return self.generic_visit(node)

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'manifest':
            _changes['manifest'] += 1
            return [node, *ast.parse("""
manifest.update({'control_deterministic_algorithms': args.deterministic_algorithms,
    'control_deterministic_warn_only': False, 'comparison_control': True,
    'cause_isolated': False, 'prior_comparison': {'path': str(PRIOR), 'sha256': PRIOR_SHA},
    'end_to_end_half_elapsed_verified': False})
if args.deterministic_algorithms:
    manifest['command'].insert(2, 'CUBLAS_WORKSPACE_CONFIG=:4096:8')
""").body]
        return node


exec(compile(ast.fix_missing_locations(ControlParent().visit(_build_tree)), __file__, 'exec'), globals())
if _changes != {'namespace': 1, 'kind': 1, 'mode': 1, 'branches': 1, 'manifest': 1}:
    raise ValueError('Pinned zero-step parent structure changed: ' + str(_changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMBASECACHEREPEAT1')
    parser.add_argument('--first-cycle-receipt', type=Path)
    parser.add_argument('--first-cycle-receipt-sha')
    parser.add_argument('--deterministic-algorithms', action='store_true',
        help='Apply strict Torch determinism and CUBLAS workspace to ALL three branches; declared control variant.')
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact BASE repeat-control CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__': main()
