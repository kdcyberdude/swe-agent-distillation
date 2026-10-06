"""ROOT-only full BASE same-state cache diagnostic, held for an actual control verdict."""
import ast
import inspect
from types import FunctionType

import launch_qat_native_marlin_BASE_partial_parent_v1 as _full_parent_template_v1
import BASE_cache_resolved_control_gate_v1 as control_gate

for name, value in _full_parent_template_v1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _full_parent_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _full_parent_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; globals()[name] = function

WORKER = G / 'adapters/qat_native_marlin_BASE_full_worker_v1.py'
PARENT_PACKET = G / 'reports/launch_qat_native_marlin_BASE_full_parent_v1_CPU_candidate.json'
AUDIT = G / 'reports/qat_native_marlin_BASE_full_source_audit_v1.json'
_source_pins = source_pins


def source_pins():
    pins = _source_pins()
    packet = c.checked(control_gate.PACKET, control_gate.PACKET_SHA)
    pins.update(packet['source_sha256'])
    for path in (control_gate.PACKET, control_gate.REVIEW,
        G / 'tests/test_qat_native_marlin_BASE_full_v1.py', _full_parent_template_v1.AUDIT):
        pins[str(path.relative_to(R))] = p.sha(path)
    c.require(p.sha(control_gate.REVIEW) == control_gate.REVIEW_SHA, 'Exact independent control review required')
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import qat_native_marlin_BASE_full_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[2]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
_,_,inputs=worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'BASE_full_actual_input_CPU_preflight_pass','CUDA_initialized':False,
 'original_group_calls':inputs['plan']['original_calls'],'selected_original_calls':144,
 'partial_workload':False,'optimizer_steps':0,'exports':0,'input_consumption':False,
 'checkpoint_consumption':False,'complete_cycle_verified':False,'full_K6_speed_qualification':False}))
"""
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
        'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
    if manifest['control_deterministic_algorithms']: env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')],
        input=json.dumps(manifest), capture_output=True, text=True, timeout=1800, env=env)
    c.require(result.returncode == 0, 'Actual BASE full CPU preflight failed: ' + result.stderr)
    return json.loads(result.stdout)


_build_tree = ast.parse(inspect.getsource(_full_parent_template_v1.build))
_build_tree.body[0].name = '_original_full_build'
_changes = {'namespace': 0, 'kind': 0, 'mode': 0, 'selection': 0, 'partial': 0, 'count': 0, 'timeout': 0, 'manifest': 0}


class FullParent(ast.NodeTransformer):
    def visit_Constant(self, node):
        mapping = {r'RESUMBASECACHE[A-Z0-9]{1,48}': (r'RESUMBASECACHEFULL[A-Z0-9]{1,32}', 'namespace'),
            'qat_native_marlin_BASE_partial_parent_v1': ('qat_native_marlin_BASE_full_parent_v1', 'kind'),
            'historical_initial_BASE_group1_partial_zero_step': ('historical_initial_BASE_group1_full_zero_step', 'mode'),
            'first_real_original_call_per_rank': ('all_original_calls', 'selection')}
        if isinstance(node.value, str) and node.value in mapping:
            node.value, label = mapping[node.value]; _changes[label] += 1
        elif node.value == '--master-port=29801': node.value = '--master-port=29802'
        elif type(node.value) is int and node.value == 29801: node.value = 29802
        return node

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant): continue
            if key.value == 'partial_workload':
                _changes['partial'] += 1; value.value = False
            elif key.value == 'selected_original_calls':
                _changes['count'] += 1; value.value = 144
            elif key.value == 'timeout_seconds':
                _changes['timeout'] += 1; value.value = 10800
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'manifest':
            _changes['manifest'] += 1
            return [ast.parse("pins.update(args._resolved_control['source_and_evidence_sha256'])").body[0], node,
                *ast.parse("""
manifest.update({'resolved_control_verdict': {'path': str(args.resolved_control_verdict.resolve()),
    'sha256': args.resolved_control_verdict_sha}, 'branch_backend': args._resolved_control['branch_backend'],
    'control_deterministic_algorithms': args._resolved_control['branch_backend']['control_deterministic_algorithms'],
    'control_deterministic_warn_only': False, 'end_to_end_half_elapsed_verified': False})
manifest['source_sha256'] = dict(sorted(pins.items()))
if manifest['control_deterministic_algorithms']:
    manifest['command'].insert(2, 'CUBLAS_WORKSPACE_CONFIG=:4096:8')
""").body]
        return node


exec(compile(ast.fix_missing_locations(FullParent().visit(_build_tree)), __file__, 'exec'), globals())
if _changes != {'namespace': 1, 'kind': 1, 'mode': 1, 'selection': 1, 'partial': 2, 'count': 2, 'timeout': 2, 'manifest': 1}:
    raise ValueError('Pinned full parent structure changed: ' + str(_changes))


def build(args):
    c.require(re.fullmatch(r'RESUMBASECACHEFULL[A-Z0-9]{1,32}', args.id), 'Fresh separate full BASE namespace required')
    c.require(not (G / 'experiments' / args.id).exists(), 'Create-only full BASE namespace already exists')
    if args.resolved_control_verdict is None and args.resolved_control_verdict_sha is None:
        c.require(not args.execute, 'Full diagnostic held until actual ROOT resolved-current-boot all6 control verdict')
        c.verify_pins(source_pins())
        return None, {'status': 'CPU_full_BASE_dry_held_pending_actual_resolved_control', 'launch_admitted': False,
            'CUDA_initialized': False, 'optimizer_steps': 0, 'exports': 0, 'input_consumption': False,
            'checkpoint_consumption': False, 'partial_workload': False, 'selected_original_calls': 144,
            'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False,
            'end_to_end_half_elapsed_verified': False, 'timeout_seconds': 10800,
            'host_RAM_bound_GiB': 192, 'master_port': 29802}
    c.require(args.resolved_control_verdict is not None and bool(args.resolved_control_verdict_sha)
        and args.first_cycle_receipt is not None and bool(args.first_cycle_receipt_sha),
        'Exact actual resolved-control and earned first-cycle links both required')
    args._resolved_control = control_gate.verify({'path': str(args.resolved_control_verdict.resolve()),
        'sha256': args.resolved_control_verdict_sha})
    try: return _original_full_build(args)
    finally: del args._resolved_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMBASECACHEFULL1')
    parser.add_argument('--first-cycle-receipt', type=Path)
    parser.add_argument('--first-cycle-receipt-sha')
    parser.add_argument('--resolved-control-verdict', type=Path)
    parser.add_argument('--resolved-control-verdict-sha')
    args = parser.parse_args()
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact full BASE diagnostic CPU source packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__': main()
