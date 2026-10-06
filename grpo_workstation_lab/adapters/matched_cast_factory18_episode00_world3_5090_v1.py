"""Factory18 complete fresh93 episode00 replay with private three5090 bindings."""
import argparse
from pathlib import Path
from types import FunctionType, ModuleType

import matched_cast_episode00_world3_v1 as frozen
import natural17_operation_trace_world3_v1 as original_controls
import qat_bf16_world3_offload_policy_v1 as original_loader
import qat_load_probe as identities

ROOT, LAB = frozen.ROOT, frozen.LAB
IDENT = 'MATCHEDCASTFACTORY18EPISODE00WORLD35090V1'
UNIT = 'grpo-lab-matchedcastfactory18episode00world35090v1.service'
EXPECTED_GPUS = tuple(identities.EXPECTED_GPUS[i] for i in (0, 1, 5))
previous = original_controls.previous

# Both the loader's early scope check and init_policy's internal check use this
# private module. No shared loader or identity module globals are changed.
loader = ModuleType('factory18_episode00_private_world3_5090_loader')
loader.__dict__.update(original_loader.__dict__)
scope_code = original_loader.require_loader_scope.__code__.replace(co_consts=tuple(
    '0,1,5' if item == '2,3,4' else item.replace('three4090', 'three5090')
        if isinstance(item, str) else item
    for item in original_loader.require_loader_scope.__code__.co_consts))
loader.require_loader_scope = FunctionType(scope_code, loader.__dict__)
loader.init_policy = FunctionType(original_loader.init_policy.__code__, loader.__dict__)
assert_rank_gpu_identity = FunctionType(identities.assert_rank_gpu_identity.__code__,
    {**identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS})
verify_rank_gpu = FunctionType(identities.verify_rank_gpu.__code__,
    {**identities.__dict__, 'EXPECTED_GPUS': EXPECTED_GPUS,
        'assert_rank_gpu_identity': assert_rank_gpu_identity})


def make_policy(base):
    import qat_bf16_recomputed_policy_v18 as factory
    return factory.make_policy(base)


def mapped_constant(value):
    if value == (2, 3, 4):
        return (0, 1, 5)
    if isinstance(value, str):
        value = value.replace('qat_bf16_recomputed_policy_v9', 'qat_bf16_recomputed_policy_v18')
        value = value.replace('plainfactory9', 'factory18_weighted361_and_V_rsqrt60')
        value = value.replace('three4090', 'three5090')
        value = value.replace('compiledmath corrections', 'additional compiledmath corrections')
        return value
    return value


_scope = {**frozen.__dict__, '__file__': __file__, 'IDENT': IDENT, 'UNIT': UNIT, 'make_policy': make_policy}
_preflight_code = frozen.preflight.__code__.replace(
    co_consts=tuple(mapped_constant(item) for item in frozen.preflight.__code__.co_consts))
_original_preflight = FunctionType(_preflight_code, _scope)


def preflight(path):
    manifest, evidence, segments = _original_preflight(path)
    frozen.require(manifest.get('weighted_norm_arithmetic')
        == 'actor93_FP32_rsqrt_BF16_preweight_BF16_weight_product'
        and manifest.get('weighted_norm_count') == 361
        and manifest.get('unweighted_v_norm_arithmetic') == 'actor93_FP32_rsqrt_final_BF16'
        and manifest.get('unweighted_v_norm_count') == 60,
        'exact factory18 weighted361 plus V-rsqrt60 semantics required')
    request = manifest['resource_request']
    frozen.require(request['physical_gpu_indices'] == [0, 1, 5]
        and request['gpu_uuids'] == [row[1] for row in EXPECTED_GPUS]
        and request['cpu_threads'] == 12
        and request['host_ram_peak_gib_estimate'] + request['host_ram_reserve_gib'] == 100
        and request['timeout_seconds'] == 900 and request['timeout_stop_seconds'] == 30
        and request['docker_slots'] == 0, 'exact bounded three5090 replay resources required')
    return manifest, evidence, segments


_scope['preflight'] = preflight
_run_code = frozen.run.__code__.replace(
    co_names=tuple('matched_cast_factory18_episode00_world3_5090_v1'
        if item == 'natural17_operation_trace_world3_v1' else item
        for item in frozen.run.__code__.co_names),
    co_consts=tuple(mapped_constant(item) for item in frozen.run.__code__.co_consts))
run = FunctionType(_run_code, _scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
