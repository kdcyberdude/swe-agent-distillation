"""ROOT-only bounded fullmodel head8 control; held for actual COMMON verdict."""
import ast
import inspect
from types import FunctionType

import launch_qat_native_marlin_BASE_partial_parent_v1 as _head8_parent_template
for name, value in _head8_parent_template.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _head8_parent_template.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _head8_parent_template.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
sys.path.insert(0, str(G / 'adapters'))
import short_local_head8_six_call_worker_v1 as worker
import BASE_cache_resolved_control_gate_v1 as control_gate

WORKER, PARENT_PACKET = Path(worker.__file__), worker.CPU_PACKET
CONTROL_GATE_SHA = '0735ad84ee7077561af57702f157946c5bdd3f3adb31514069dd0e5a4e9fe350'


def source_pins():
    c.require(p.sha(Path(control_gate.__file__)) == CONTROL_GATE_SHA, 'Frozen actual repeat-control verdict verifier required')
    pins = dict(c.checked(control_gate.PACKET, control_gate.PACKET_SHA)['source_sha256'])
    pins.update(c.checked(worker.BACKEND_PACKET, worker.BACKEND_PACKET_SHA)['source_sha256'])
    pending = [Path(__file__), WORKER, G / 'tests/test_short_local_head8_six_call_v1.py']
    seen = set(); directories = (G / 'adapters', G / 'orchestration', G / 'tests', R / 'benchmarks')
    while pending:
        path = pending.pop().resolve()
        if path in seen: continue
        seen.add(path)
        relative, digest = str(path.relative_to(R)), p.sha(path)
        c.require(relative not in pins or pins[relative] == digest, 'Original diagnostic source changed')
        pins[relative] = digest
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                for directory in directories:
                    candidate = directory / (name.split('.')[0] + '.py')
                    if candidate.is_file(): pending.append(candidate); break
    for path in (control_gate.PACKET, control_gate.REVIEW, worker.BACKEND_PACKET,
        R / 'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'):
        pins[str(path.relative_to(R))] = p.sha(path)
    c.verify_pins(pins)
    return dict(sorted(pins.items()))


def validate_manifest_without_writing(manifest):
    code = """import json,sys
from pathlib import Path
sys.path[:0]=[sys.argv[1],sys.argv[2]]
import short_local_head8_six_call_worker_v1 as worker
manifest=json.load(sys.stdin);expected=Path(sys.argv[3]);original=worker.controls.read_json
worker.controls.read_json=lambda path:manifest if Path(path).resolve()==expected else original(path)
_,_,inputs=worker.preflight(expected)
import torch
assert not torch.cuda.is_initialized()
print(json.dumps({'status':'actual_BASE_selected6_head8_CPU_preflight_pass','CUDA_initialized':False,
 'original_group_calls':inputs['plan']['original_calls'],'selected_original_calls':6,'optimizer_steps':0,
 'exports':0,'input_consumption':False,'checkpoint_consumption':False,'production_admission':False}))
"""
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), '-c', code, str(G / 'adapters'), str(G / 'orchestration'),
        str(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')], input=json.dumps(manifest),
        capture_output=True, text=True, timeout=1800, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '',
        'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'})
    c.require(result.returncode == 0, 'Actual sixcall head8 CPU admission failed: ' + result.stderr)
    return json.loads(result.stdout)


_build_tree = ast.parse(inspect.getsource(_head8_parent_template.build))
_build_tree.body[0].name = '_actual_build'
_build_changes = {'id': 0, 'kind': 0, 'mode': 0, 'branches': 0, 'diagnostic': 0, 'command_port': 0, 'port': 0, 'manifest': 0}
for node in ast.walk(_build_tree):
    if isinstance(node, ast.Constant):
        changes = {r'RESUMBASECACHE[A-Z0-9]{1,48}': ('id', r'RESUMBASEHEAD8[A-Z0-9]{1,32}'),
            'qat_native_marlin_BASE_partial_parent_v1': ('kind', 'short_local_head8_six_call_parent_v1'),
            'historical_initial_BASE_group1_partial_zero_step': ('mode', 'historical_BASE_first6_short_local_head8'),
            'cache_storage_diagnostic': ('diagnostic', 'local_head8_diagnostic'),
            '--master-port=29801': ('command_port', '--master-port=29807'), 29801: ('port', 29807)}
        if node.value in changes:
            label, node.value = changes[node.value]; _build_changes[label] += 1
    if isinstance(node, ast.List) and ast.unparse(node) == "['baseline', 'whole_cpu_cache']":
        node.elts = [ast.Constant(name) for name in worker.benchmark.BRANCHES]; _build_changes['branches'] += 1
for index, node in reversed(list(enumerate(_build_tree.body[0].body))):
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'manifest':
        _build_changes['manifest'] += 1
        _build_tree.body[0].body[index:index + 1] = [ast.parse("pins.update(args._head8_links)").body[0], node,
            *ast.parse("manifest.update(args._head8_fields)\nmanifest['command'].insert(2, 'CUBLAS_WORKSPACE_CONFIG=:4096:8')").body]
c.require(_build_changes == dict.fromkeys(_build_changes, 1), 'Exact original bounded parent boundaries required')
exec(compile(ast.fix_missing_locations(_build_tree), __file__, 'exec'), globals())


def build(args):
    if args.resolved_control_verdict is None or args.independent_review is None:
        c.require(not args.execute, 'Actual resolved COMMON verdict and independent source review required')
        return None, {'status': 'CPU_selected6_head8_dry_pending_actual_COMMON_verdict_and_review',
            'CUDA_initialized': False, 'launch_admitted': False, 'optimizer_steps': 0, 'exports': 0,
            'physical_gpu_indices': list(range(6)), 'host_RAM_bound_GiB': 192, 'cpu_threads': 24,
            'timeout_seconds': 1800, 'selected_original_calls': 6, 'original_group_calls': 144,
            'maximum_head8_context_inclusive': 16384, 'all_long_contexts_original_V8': True,
            'comparison_branches': list(worker.benchmark.BRANCHES), 'COMMON_deterministic_algorithms': True,
            'production_admission': False, 'whole_cycle_speed_claim': False}
    packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
    c.require(packet['kind'] == 'short_local_head8_six_call_v1_CPU_candidate' and packet['CPU_checks_status'] == 'pass'
        and packet['CUDA_initialized'] is False and packet['source_sha256'] == source_pins(), 'Exact CPU source candidate required')
    review = worker.native.checked(args.independent_review)
    c.require(review['kind'] == 'short_local_head8_six_call_v1_independent_source_review' and review['status'] == 'pass'
        and review['independent_review'] is True and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)}, 'Exact independent sixcall review required')
    resolved = control_gate.verify(args.resolved_control_verdict)
    c.require(resolved['branch_backend']['control_deterministic_algorithms'] is True, 'Actual strict COMMON control required')
    args._head8_links = dict(resolved['source_and_evidence_sha256'])
    for spec in (args.independent_review, {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)}):
        args._head8_links.update(cycle_gate.pinned(spec))
    args._head8_fields = {'resolved_control_verdict': args.resolved_control_verdict,
        'branch_backend': resolved['branch_backend'], 'control_deterministic_algorithms': True,
        'control_deterministic_warn_only': False, 'head8_CPU_candidate': {'path': str(PARENT_PACKET), 'sha256': p.sha(PARENT_PACKET)},
        'independent_head8_source_review': args.independent_review, 'maximum_head8_context_inclusive': 16384,
        'all_greater_than_16384_original_V8': True, 'whole_CPU_cache_enabled': False}
    try: return _actual_build(args)
    finally: del args._head8_links, args._head8_fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMBASEHEAD8CONTROL1')
    parser.add_argument('--first-cycle-receipt', type=Path); parser.add_argument('--first-cycle-receipt-sha')
    for name in ('resolved-control-verdict', 'independent-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('resolved_control_verdict', 'independent_review'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Actual path and SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    manifest, ready = build(args)
    print(json.dumps(execute(manifest, ready) if args.execute else {'manifest': manifest, **ready}), flush=True)


if __name__ == '__main__': main()
