"""ROOT-only original baseline repeat/head8 six-call fullmodel diagnostic."""
import ast
import copy
import inspect
from types import FunctionType

import qat_native_marlin_BASE_repeat_control_worker_v1 as _head8_worker_template
for name, value in _head8_worker_template.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _head8_worker_template.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _head8_worker_template.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import short_local_head8_six_call_comparison_v1 as benchmark
import BASE_cache_resolved_control_gate_v1 as control_gate

CPU_PACKET = LAB / 'reports/short_local_head8_six_call_v1_CPU_candidate.json'
BACKEND_PACKET = LAB / 'reports/gemma_short_local_head8_attention_v1_CPU_candidate.json'
BACKEND_PACKET_SHA = '1b0759616dd252d1058f155698c000ac1949af3832876dc5595b6fafbb97a34f'

_preflight_tree = ast.parse(inspect.getsource(_head8_worker_template._repeat_template_v1.preflight))
_preflight_tree.body[0].name = '_head8_core_preflight'
_preflight_changes = {'kind': 0, 'id': 0, 'mode': 0, 'branches': 0, 'diagnostic': 0}
for node in ast.walk(_preflight_tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        changes = {'qat_native_marlin_BASE_partial_parent_v1': ('kind', 'short_local_head8_six_call_parent_v1'),
            r'RESUMBASECACHE[A-Z0-9]{1,48}': ('id', r'RESUMBASEHEAD8[A-Z0-9]{1,32}'),
            'historical_initial_BASE_group1_partial_zero_step': ('mode', 'historical_BASE_first6_short_local_head8'),
            'cache_storage_diagnostic': ('diagnostic', 'local_head8_diagnostic')}
        if node.value in changes:
            label, node.value = changes[node.value]; _preflight_changes[label] += 1
    if isinstance(node, ast.List) and ast.unparse(node) == "['baseline', 'whole_cpu_cache']":
        node.elts = [ast.Constant(name) for name in benchmark.BRANCHES]; _preflight_changes['branches'] += 1
require(_preflight_changes == dict.fromkeys(_preflight_changes, 1), 'Exact original six-call admission boundaries required')
exec(compile(ast.fix_missing_locations(_preflight_tree), __file__, 'exec'), globals())


def preflight(path):
    import torch
    require(not torch.cuda.is_initialized(), 'Short head8 admission must precede CUDA')
    manifest = controls.read_json(path)
    spec = manifest['head8_CPU_candidate']; packet = native.checked(spec)
    require(Path(spec['path']).resolve() == CPU_PACKET and packet['kind'] == 'short_local_head8_six_call_v1_CPU_candidate'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
        'Exact CPU diagnostic packet required')
    review = native.checked(manifest['independent_head8_source_review'])
    require(review['kind'] == 'short_local_head8_six_call_v1_independent_source_review'
        and review['status'] == 'pass' and review['independent_review'] is True
        and review['source_sha256'] == packet['source_sha256'] and review['reviewed_packet'] == spec,
        'Exact independent six-call source review required')
    backend = native.checked({'path': str(BACKEND_PACKET), 'sha256': BACKEND_PACKET_SHA})
    resolved = control_gate.verify(manifest['resolved_control_verdict'])
    require(manifest['control_deterministic_algorithms'] is True and manifest['control_deterministic_warn_only'] is False
        and resolved['branch_backend']['control_deterministic_algorithms'] is True
        and manifest['branch_backend'] == resolved['branch_backend']
        and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Same actual resolved strict COMMON backend required')
    for pins in (packet['source_sha256'], backend['source_sha256'], resolved['source_and_evidence_sha256']):
        require(all(manifest['source_sha256'].get(relative) == digest for relative, digest in pins.items()),
            'Every backend/control/diagnostic source and actual proof must be pinned')
    result = _head8_core_preflight(path)
    inputs = result[2]
    for rank in range(6):
        schedule = benchmark.selected_schedule(inputs['rollouts'], inputs['advantages'], rank)
        require(len(schedule) == 1 and schedule[0][3] and len(schedule[0][1].input_ids) <= 16384,
            'No alternate firstcall or long-context head8 admission')
    inputs['control_deterministic_algorithms'] = True
    require(not torch.cuda.is_initialized(), 'CPU admission initialized CUDA')
    return result


_run_tree = copy.deepcopy(_head8_worker_template._run_tree)
_run_changes = 0
for node in ast.walk(_run_tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and 'cache' in node.value:
        node.value = node.value.replace('whole_cpu_cache', 'short_local_head8').replace('cache', 'head8')
        _run_changes += 1
require(_run_changes == 11, 'Exact original repeated-control receipt labels required')
exec(compile(ast.fix_missing_locations(_run_tree), __file__, 'exec'), globals())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
