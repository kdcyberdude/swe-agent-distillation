"""Same frozen Marlin/dense component on actual 5090s; CPU compare to 4090 rows.

Only private hardware/namespace bindings change. The input remains learner-derived;
neither output equality across devices nor policy numerical qualification is assumed.
"""
import argparse
import ast
import inspect
import json
import os
from pathlib import Path
from types import CodeType, FunctionType

import actor93_marlin_o_projection_component_v1 as original
import qat_load_probe as identities

ROOT = original.ROOT
IDENT = 'ACTOR93MARLINOPROJECTIONCOMPONENT5090V1'
UNIT = 'grpo-lab-actor93marlinoprojectioncomponent5090v1.service'
OUT = original.LAB / 'experiments' / IDENT
SELECTED_GPUS = tuple(identities.EXPECTED_GPUS[index] for index in (0, 1, 5))
CONTRACT = original.CONTRACT
REFERENCE_ROOT = original.OUT


def _constant_code(code):
    replacements = {(2, 3, 4): (0, 1, 5), 29741: 29744,
        'Exact bounded three4090 component resource scope required':
        'Exact bounded three5090 component resource scope required'}
    def replace(value):
        if isinstance(value, CodeType):
            return _constant_code(value)
        try:
            return replacements.get(value, value)
        except TypeError:
            return value
    return code.replace(co_consts=tuple(replace(value) for value in code.co_consts))


def _hardware_function(function, namespace):
    """The original fixed contiguous slice cannot represent GPUs 0/1/5."""
    tree = ast.parse(inspect.getsource(function))
    replacements = []
    class HardwareBinding(ast.NodeTransformer):
        def visit_Subscript(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(
                    ast.parse('identities.EXPECTED_GPUS[2:5]', mode='eval').body,
                    include_attributes=False):
                replacements.append('selected_gpu_slice')
                return ast.copy_location(ast.Name(id='SELECTED_GPUS', ctx=ast.Load()), node)
            return self.generic_visit(node)
        def visit_Constant(self, node):
            values = {'2,3,4': '0,1,5', 'Exactly three4090 CUDA devices required':
                'Exactly three5090 CUDA devices required'}
            if isinstance(node.value, str) and node.value in values:
                replacements.append(node.value)
                return ast.copy_location(ast.Constant(values[node.value]), node)
            return node
    tree = HardwareBinding().visit(tree)
    expected = ['2,3,4', 'selected_gpu_slice'] if function.__name__ == 'execution_gate' else [
        'Exactly three4090 CUDA devices required', 'selected_gpu_slice']
    original.require(replacements == expected, 'Unexpected frozen hardware AST substitution')
    compiled = compile(ast.fix_missing_locations(tree), inspect.getsourcefile(function), 'exec')
    code = next(value for value in compiled.co_consts if isinstance(value, CodeType))
    return FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)


_namespace = {**original.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'OUT': OUT,
    'SELECTED_GPUS': SELECTED_GPUS}
for _name, _value in tuple(original.__dict__.items()):
    if isinstance(_value, FunctionType) and _value.__module__ == original.__name__:
        _namespace[_name] = FunctionType(_value.__code__, _namespace, _name,
            _value.__defaults__, _value.__closure__)
_original_preflight = FunctionType(_constant_code(original.preflight.__code__), _namespace)
_namespace['execution_gate'] = _hardware_function(original.execution_gate, _namespace)
_component_run = _hardware_function(original.run, _namespace)


def preflight(path):
    manifest, reference = _original_preflight(path)
    req = manifest['resource_request']
    original.require(req['gpu_uuids'] == [row[1] for row in SELECTED_GPUS]
        and req['cpu_threads'] == 9
        and req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] == 16
        and req['artifact_root'] == str(OUT), 'Exact 5090 UUID/RAM/CPU/output binding required')
    refs = manifest['crosshardware_reference']
    original.require(refs['scope'] == 'frozen actual 4090 component row0 outputs'
        and refs['unknown_equality_required'] is False
        and len(refs['ranks']) == 3, 'Exact observational 4090 reference contract required')
    for rank, item in enumerate(refs['ranks']):
        original.require(item['rank'] == rank
            and ROOT / item['result'] == REFERENCE_ROOT / f'rank_{rank}_result.json'
            and ROOT / item['rows'] == REFERENCE_ROOT / f'rank_{rank}_component_output_rows.pt'
            and original.digest(ROOT / item['result']) == item['result_sha256']
            and original.digest(ROOT / item['rows']) == item['rows_sha256'],
            'Frozen 4090 raw reference changed')
        result = original.read_json(ROOT / item['result'])
        original.require(result['status'] == 'actor93_marlin_o_projection_component_complete'
            and result['artifact_sha256'] == item['rows_sha256']
            and result['component_contract'] == CONTRACT,
            'Actual 4090 component receipt differs')
    return manifest, reference


_namespace['preflight'] = preflight


def run(path):
    _component_run(path)
    # The original gate and one component run have finished. These are CPU row reads.
    import torch
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank = int(os.environ['LOCAL_RANK'])
    manifest = original.read_json(path)
    current_path = OUT / f'rank_{rank}_component_output_rows.pt'
    current_result = original.read_json(OUT / f'rank_{rank}_result.json')
    current = torch.load(current_path, map_location='cpu', weights_only=True)
    comparisons = {}
    for item in manifest['crosshardware_reference']['ranks']:
        previous = torch.load(ROOT / item['rows'], map_location='cpu', weights_only=True)
        original.require(torch.equal(current['input_row'], previous['input_row']),
            'Crosshardware comparison input bytes differ')
        comparisons[str(item['rank'])] = {str(count): {
            kind + '_5090_vs_4090': original.compare(current['rows'][str(count)][kind],
                previous['rows'][str(count)][kind]) for kind in ('native', 'dense')}
            for count in original.COUNTS}
        previous_result = original.read_json(ROOT / item['result'])
        original.require(current_result['source_checkpoint_tensor_sha256']
            == previous_result['source_checkpoint_tensor_sha256']
            and current_result['native_prepared_tensor_sha256']
            == previous_result['native_prepared_tensor_sha256'],
            'Crosshardware prepared/checkpoint tensor bytes differ')
    atomic_new_json(OUT / f'rank_{rank}_crosshardware_result.json', {
        'status': 'actual_5090_vs_frozen_4090_component_comparison_complete',
        'rank': rank, 'current_rows_sha256': original.digest(current_path),
        'reference': manifest['crosshardware_reference'], 'comparisons': comparisons,
        'same_input_checkpoint_prepared_weight_bytes': True,
        'component_contract': CONTRACT, 'source_sha256': manifest['source_sha256'],
        'unknown_equality_required': False, 'policy_numerical_qualified': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.manifest)
    else:
        run(args.manifest)
