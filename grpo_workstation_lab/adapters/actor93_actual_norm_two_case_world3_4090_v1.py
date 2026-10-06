"""Capture-only factory19 actual norms on genuine cases0/13; one frozen load."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import matched_cast_norm_two_case_world3_v3 as frozen
import qat_bf16_recomputed_policy_v19 as factory19
import qat_actor_native_marlin_linear_v1 as native
from actor93_actual_norm_audit_capture_v1 import ActualNormAudit

ROOT, LAB = frozen.ROOT, frozen.LAB
IDENT = 'ACTOR93ACTUALNORMTWOCASEWORLD34090V1'
UNIT = 'grpo-lab-actor93actualnormtwocaseworld34090v1.service'
PHASE = 'factory19_capture_only_actual_norms'
ARMS = ((PHASE, True),)
require, digest, read_json = frozen.require, frozen.digest, frozen.read_json
cases, binding, norm = frozen.cases, frozen.binding, frozen.norm
_base_preflight = FunctionType(frozen._base_preflight.__code__,
    {**frozen._base_preflight.__globals__, 'IDENT': IDENT, 'UNIT': UNIT, '__file__': __file__})
_AUDIT = None


def make_policy(base):
    global _AUDIT
    _AUDIT = ActualNormAudit()
    return _AUDIT.install(factory19.make_policy(base))


def preflight(path):
    manifest, evidence, segments = _base_preflight(path)
    require(manifest.get('norm_arms') == [PHASE] and manifest.get('segment_indices') == [0, 13]
        and manifest.get('policy_overlay_factory') == 'qat_bf16_recomputed_policy_v19'
        and manifest.get('norm_audit_contract') == {'norm_hooks': 421, 'known_native_reference_norms': 421,
            'unknown_QKV_endpoint_references': 0, 'capture_only': True, 'policy_outputs_replaced': False,
            'maximum_saved_tensor_bytes': 64 * 1024**2, 'norm_token_chunk': 1024},
        'Exact capture-only factory19 actual norm scope required')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [2, 3, 4] and request['host_ram_peak_gib_estimate'] == 112
        and request['host_ram_reserve_gib'] == 16 and request['docker_slots'] == 0,
        'Exact bounded native world3/4090/128GiB scope required')
    for source in (factory19.__file__, native.__file__, ActualNormAudit.__module__.replace('.', '/') + '.py'):
        if not Path(source).is_absolute(): source = LAB / 'adapters' / source
        cases.pinned(source, manifest['source_sha256'])
    return manifest, evidence, [segments[i] for i in (0, 13)]


def finish_norm_case(output, rank):
    from learner_suffix_discriminator_v2 import atomic_new_json
    result = _AUDIT.finish()
    atomic_new_json(output / f"rank_{rank}_segment_{result['case']['segment_index']}_actual_norm_audit.json", result)


def begin_norm_case(case):
    _AUDIT.begin(case)


def publish_norm_capture(output, rank):
    import torch
    from learner_suffix_discriminator_v2 import atomic_new_json
    path = output / f'rank_{rank}_actual_norm_input_output_rows.pt'
    with path.open('xb') as stream: torch.save({'rows': _AUDIT.saved}, stream)
    require(path.stat().st_size <= 66 * 1024**2, 'Only bounded actual norm input/output samples permitted')
    atomic_new_json(output / f'rank_{rank}_actual_norm_capture_receipt.json', {
        'artifact_path': str(path), 'artifact_sha256': digest(path), 'saved_tensor_bytes': _AUDIT.saved_bytes,
        'hook_calls': len(_AUDIT.records), 'policy_outputs_replaced': False,
        'native_backend_cache': native.cache_readout(),
        'native_reference_unavailable_norms': sum(not row['reference_available'] for row in _AUDIT.records),
        'source_scope': 'Actual factory19 inputs; actor input tensors not captured'})


# Preserve the original4090 world3 load/forward/scorer/headcapture; add only
# case metadata and capture receipts, one native19 arm instead of V3's two.
_tree = ast.parse(inspect.getsource(frozen.run))
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Dict):
        for _index, _key in enumerate(_node.keys):
            if isinstance(_key, ast.Constant) and _key.value == 'scope':
                _node.values[_index] = ast.Constant(value='Capture-only nativefactory19 realnorminputs/outputs, cases0/13/all251 actions. Literal actor93 references cover241 width5376 plus180 QKV endpoints, selected actual nonexactrows saved. QKV pointwise standalone placement is not a historical actor batch proof. One unchanged model load, two forwards/head128/False, no optimizer or model math change.')
            if isinstance(_key, ast.Constant) and _key.value == 'backbone_forwards': _node.values[_index] = ast.Constant(value=2)
            if isinstance(_key, ast.Constant) and _key.value == 'status' and isinstance(_node.values[_index], ast.Constant) \
                    and _node.values[_index].value == 'matched_cast_norm_two_case_world3_v3_complete':
                _node.values[_index] = ast.Constant(value='actor93_actual_norm_two_case_world3_4090_v1_complete')
for _node in ast.walk(_tree):
    if isinstance(_node, ast.For) and isinstance(_node.target, ast.Name) and _node.target.id == 'case':
        _node.body.insert(0, ast.Expr(value=ast.Call(func=ast.Name(id='begin_norm_case', ctx=ast.Load()), args=[ast.Name(id='case', ctx=ast.Load())], keywords=[])))
        _node.body.append(ast.Expr(value=ast.Call(func=ast.Name(id='finish_norm_case', ctx=ast.Load()), args=[ast.Name(id='output', ctx=ast.Load()), ast.Name(id='rank', ctx=ast.Load())], keywords=[])))
    if isinstance(_node, ast.For) and isinstance(_node.target, ast.Tuple) and any(isinstance(item, ast.Name) and item.id == 'phase' for item in _node.target.elts):
        _node.body.append(ast.Expr(value=ast.Call(func=ast.Name(id='publish_norm_capture', ctx=ast.Load()), args=[ast.Name(id='output', ctx=ast.Load()), ast.Name(id='rank', ctx=ast.Load())], keywords=[])))
_namespace = {**frozen.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), _namespace)
run = _namespace['run']


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument('--manifest', required=True)
    parser.add_argument('--preflight-only', action='store_true'); args = parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
