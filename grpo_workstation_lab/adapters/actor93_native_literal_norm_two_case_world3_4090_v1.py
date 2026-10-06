"""One factory23 literalnorm/nativebase replay on two genuine fresh93 cases."""
import ast
import inspect
from pathlib import Path
from types import FunctionType

import matched_cast_norm_two_case_world3_v3 as frozen
import qat_bf16_recomputed_policy_v23 as factory
import qat_actor_literal_norm_forward_v1 as literal
import qat_actor_native_marlin_linear_v4 as native

ROOT, LAB = frozen.ROOT, frozen.LAB
IDENT = 'ACTOR93NATIVELITERALNORMTWOCASEWORLD34090V1'
UNIT = 'grpo-lab-actor93nativeliteralnormtwocaseworld34090v1.service'
PHASE = 'factory23_native_base_literal421_norms'
ARMS = ((PHASE, True),)
require, digest, read_json = frozen.require, frozen.digest, frozen.read_json
cases, binding = frozen.cases, frozen.binding
_base_preflight = FunctionType(frozen._base_preflight.__code__,
    {**frozen._base_preflight.__globals__, 'IDENT': IDENT, 'UNIT': UNIT, '__file__': __file__})
CONTRACT = {'native_base_hooks':410,'native_CPU_cache_limit_bytes':306561024,
    'literal_norm_hooks':421,'weighted_norms':361,'unweighted_V_norms':60,
    'width5376_R0_BLOCK':1024,'width5376_num_warps':8,'norm_token_chunk':1024,
    'norm_backward':'unchanged_previous_local_Torch_VJP','finiteprecision_native_derivative_proved':False}


def make_policy(base): return factory.make_policy(base)


def preflight(path):
    manifest,evidence,segments = _base_preflight(path)
    require(manifest.get('norm_arms') == [PHASE] and manifest.get('segment_indices') == [0,13]
        and manifest.get('policy_overlay_factory') == 'qat_bf16_recomputed_policy_v23'
        and manifest.get('literal_norm_contract') == CONTRACT, 'Exact literal421 norm/nativefactory23 contract required')
    request = manifest['resource_request']
    require(request['physical_gpu_indices'] == [2,3,4] and request['ports'] == [29754]
        and request['host_ram_peak_gib_estimate'] ==112 and request['host_ram_reserve_gib']==16
        and request['cpu_threads']==12 and request['docker_slots']==0, 'Exact bounded4090 world3 contract required')
    for source in (factory.__file__,literal.__file__,native.__file__): cases.pinned(source,manifest['source_sha256'])
    return manifest,evidence,[segments[i] for i in (0,13)]


# Original4090 loader/scorer/headcapture stays source-identical. Norm hooks are
# installed once on meta; remove the former V phase bool setter after FSDP.
_tree = ast.parse(inspect.getsource(frozen.run))
for _node in ast.walk(_tree):
    if isinstance(_node,ast.For) and isinstance(_node.target,ast.Tuple) and any(isinstance(item,ast.Name) and item.id=='phase' for item in _node.target.elts):
        _node.body = [item for item in _node.body if not (isinstance(item,ast.Expr) and isinstance(item.value,ast.Call)
            and isinstance(item.value.func,ast.Attribute) and item.value.func.attr=='set_actor_v_rsqrt_phase')]
    if isinstance(_node,ast.Dict):
        for _index,_key in enumerate(_node.keys):
            if isinstance(_key,ast.Constant) and _key.value=='scope':
                _node.values[_index] = ast.Constant(value='One unchanged nativebase M geometry with literalactor93 BF16421 norm forward values; previousTorch local normVJP retained. Genuinecases0/13/all251actions/head128/False; one model load/twoFW. No optimizer or qualification.')
            if isinstance(_key,ast.Constant) and _key.value=='backbone_forwards': _node.values[_index]=ast.Constant(value=2)
            if isinstance(_key,ast.Constant) and _key.value=='status' and isinstance(_node.values[_index],ast.Constant) and _node.values[_index].value=='matched_cast_norm_two_case_world3_v3_complete':
                _node.values[_index]=ast.Constant(value='actor93_native_literal_norm_two_case_world3_4090_v1_complete')
                _node.keys.extend([ast.Constant(value='native_backend_cache'),ast.Constant(value='literal_norm_readout')])
                _node.values.extend([ast.parse('native.cache_readout()',mode='eval').body,ast.parse('literal.norm_readout()',mode='eval').body])
_namespace = {**frozen.__dict__, **globals()}
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),_namespace)
run = _namespace['run']


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True)
    parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight(args.manifest)
    else:run(args.manifest)
