"""One exact2053 deterministic baseline/candidate/fallback control, one5090."""
import ast
import inspect
import os
from types import FunctionType

import kv_accumulator_attention_component_v1 as previous

ROOT, LAB, shared = previous.ROOT, previous.LAB, previous.shared
IDENT = 'KVACCUMULATORDETERMINISM5090V1'
UNIT = 'grpo-lab-kvaccumulatordeterminism5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/kv_accumulator_determinism_control_v1.json'
CONTRACT = {**previous.CONTRACT, 'cases': [{**previous.CONTRACT['cases'][2], 'rank': 0}],
    'rank2_forced_fallback_check': False, 'rank0_forced_fallback_check': True,
    'deterministic_algorithms': True, 'deterministic_warn_only': False,
    'input_seed': 32202, 'normal_mode_control': 'Reuse actual same-baseline fallback result from prior rank2; no normal repeat.'}


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT, 'Exact one2053 deterministic scope required')
    for relative, expected in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / relative) == expected, 'Pinned deterministic source changed: ' + relative)
    old = shared.read_json(ROOT / manifest['normal_mode_actual_result'])
    shared.require(old['case'] == previous.CONTRACT['cases'][2]
        and old['fallback']['readout']['mode'] == 'attention8_fallback'
        and old['fallback']['checks']['dQ']['exact_equal'] is False
        and manifest['reference_input_sha256'] == old['input_sha256'], 'Actual same-baseline nondeterminism control changed')
    shared.model_identity(ROOT / manifest['model_identity_receipt'])
    req = manifest['resource_request']
    shared.require(req['physical_gpu_indices'] == [0] and req['ports'] == [29796]
        and req['cpu_threads'] == 2 and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] == 8
        and req['per_gpu_peak_vram_gib_estimate'] == 2 and req['per_gpu_reserve_gib'] == 1
        and req['timeout_seconds'] == 300 and req['docker_slots'] == 0, 'Exact single-GPU bounds required')
    return manifest, None


_gate_code = shared.execution_gate.__code__
shared.require(_gate_code.co_consts.count('0,1,5') == 1 and _gate_code.co_consts.count('3') == 1, 'Exact two lease geometry constants required')
_gate_code = _gate_code.replace(co_consts=tuple({'0,1,5': '0', '3': '1'}.get(value, value)
    if isinstance(value, str) else value for value in _gate_code.co_consts))
execution_gate = FunctionType(_gate_code, {**shared.__dict__, **globals()})


def measured(*args, **kwargs):
    import torch
    shared.require(torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(), 'Strict deterministic mode must apply to every baseline/candidate call')
    values, timing = previous.measured(*args, **kwargs)
    return values, {**timing, 'deterministic_algorithms': True, 'deterministic_warn_only': False}


_tree = ast.parse(inspect.getsource(previous.run))
_changes = []
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Assign) and ast.unparse(_node).startswith('gate = FunctionType('):
        _node.value = ast.Name(id='execution_gate', ctx=ast.Load()); _changes.append('one_GPU_ownership_gate')
    if isinstance(_node, ast.Compare) and ast.unparse(_node) == 'torch.cuda.device_count() == 3':
        _node.comparators[0] = ast.Constant(1); _changes.append('one_GPU_runtime_count')
    if isinstance(_node, ast.Call) and ast.unparse(_node) == 'range(3)':
        _node.args[0] = ast.Constant(1); _changes.append('one_rank')
    if isinstance(_node, ast.Tuple) and ast.unparse(_node) == '(0, 1, 5)':
        _node.elts = [ast.Constant(0)]; _changes.append('one_physical_GPU_identity')
    if isinstance(_node, ast.BinOp) and ast.unparse(_node) == '32200 + rank':
        _node.left = ast.Constant(32202); _changes.append('reuse_actual_seed')
    if isinstance(_node, ast.Compare) and ast.unparse(_node) == 'rank == 2':
        _node.comparators[0] = ast.Constant(0); _changes.append('one_rank_fallback')
    if isinstance(_node, ast.Constant) and _node.value == 'Exactly three independent 5090 ranks required':
        _node.value = 'Exactly one independent 5090 rank required'
    if isinstance(_node, ast.Try):
        for index, statement in enumerate(_node.body):
            if isinstance(statement, ast.Assign) and ast.unparse(statement).startswith('hashes = '):
                _node.body[index + 1:index + 1] = ast.parse("shared.require(hashes == manifest['reference_input_sha256'], 'Exact prior2053 input bytes differ')").body
                _changes.append('verify_identical_saved_input_hashes')
                break
shared.require(sorted(_changes) == sorted(['one_GPU_ownership_gate', 'one_GPU_runtime_count', 'one_rank',
    'one_physical_GPU_identity', 'reuse_actual_seed', 'one_rank_fallback', 'verify_identical_saved_input_hashes']), 'Exact control glue required')
_scope = {**previous.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _scope)
_run = _scope['run']


def run(path):
    import torch
    prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=False)
    try:
        return _run(path)
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    run(parser.parse_args().manifest)
