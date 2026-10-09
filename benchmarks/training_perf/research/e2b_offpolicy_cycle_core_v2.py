"""Source-pinned prospective protocol with separately versioned GQA arithmetic.

The sealed v1 protocol is executed in an isolated namespace. Only its private
native helper/arithmetic and output identity versions are rebound; original
q, clipped objective, masks, rewards, optimizer and audit mechanics stay intact.
No framework is imported until the mandatory protocol facade permits it.
"""
import hashlib
from pathlib import Path
import types

HERE=Path(__file__).resolve().parent
SOURCE=HERE/'e2b_offpolicy_cycle_core_v1.py'
SOURCE_SHA='7719de156d1694bdab6f0a6911c1c5934958f90af51600c32159304f6cbbcd35'
ARITHMETIC='default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'
NEW_PINS={
    'benchmarks/training_perf/research/e2b_grpo_native_v5.py':'74abdb108055e474532abe30f0334597e7f923f1ba3f5822d13b61cc74ecf828',
    'benchmarks/training_perf/research/e2b_attention_candidate_v2_integration.py':'23624be77f1243cb3bd347406f6193a875e7b215351cfd2837c80510fc185010',
}
if hashlib.sha256(SOURCE.read_bytes()).hexdigest()!=SOURCE_SHA:
    raise ValueError('Sealed prospective core v1 changed')
_basis=types.ModuleType('_e2b_offpolicy_v2_isolated_v1')
_basis.__file__=str(SOURCE)
exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),_basis.__dict__)
_basis.ARITHMETIC=ARITHMETIC
_basis.GROUP_KIND='e2b_prospective_offpolicy_fresh_K6_group_v2'
_basis.CYCLE_KIND='e2b_prospective_offpolicy_full_cycle_v2'
_basis.RESUME_FORMAT='e2b_prospective_offpolicy_resume_v2'
_basis.ADAPTER_KIND='e2b_prospective_offpolicy_actor_adapter_v2'
_original_private=_basis._private


def _private():
    value=_original_private()
    value.ARITHMETIC=ARITHMETIC
    value.PINS.update(NEW_PINS)
    value.native=_native
    return value


def _native():
    value=_private()
    # Preserve every original dependency gate; old attention files are retained
    # provenance dependencies. Only the new helper is actually selected here.
    for path,digest in value.PINS.items():
        value.required(value.sha(value.ROOT/path)==digest,'Pinned arithmetic dependency changed: '+path)
    helper=value.module('benchmarks/training_perf/research/e2b_grpo_native_v5.py','_e2b_offpolicy_native_v5')
    value.required(helper.ARITHMETIC==ARITHMETIC,'New shared-KV arithmetic identity required')
    factory=value.module('benchmarks/training_perf/research/e2b_grpo_native_v2.py','_e2b_offpolicy_factory_v2')
    return types.SimpleNamespace(BASE=factory.BASE,CONFIG_SHA256=factory.CONFIG_SHA256,
        make_policy=helper.make_policy,objective=helper.objective,
        score_selected_actions=helper.score_selected_actions,segment_loss=helper.segment_loss,
        arithmetic_context=helper.arithmetic_context,require_arithmetic_context=helper.require_arithmetic_context)


_basis._private=_private
PROTOCOL=_basis.PROTOCOL
GROUP_KIND=_basis.GROUP_KIND
CYCLE_KIND=_basis.CYCLE_KIND
RESUME_FORMAT=_basis.RESUME_FORMAT
ADAPTER_KIND=_basis.ADAPTER_KIND
MODEL=_basis.MODEL
DENSITY=_basis.DENSITY
# These are the unchanged mandatory-keyword facade functions, with isolated
# globals. Importing or executing the sealed v1 module elsewhere is unaffected.
for _name in ('native','validate_group','train_one_group','save_resume','restore_resume',
              'export_actor_adapter','full_cycle','expected_actor_shapes','validate_observed_density'):
    globals()[_name]=getattr(_basis,_name)


if __name__=='__main__':
    print({'status':'source_preparation_only','runtime_admitted':False,
        'optimization_protocol':PROTOCOL,'arithmetic_mode':ARITHMETIC,'GPU_jobs_launched':0})
