"""Same native-repack word/cost canary for a distinct contiguous-tile decoder."""
from types import FunctionType

try:
    from . import large_sft_marlin_weight_decode_probe as parent
    from . import large_sft_marlin_weight_decode_v2 as candidate
except ImportError:
    import large_sft_marlin_weight_decode_probe as parent
    import large_sft_marlin_weight_decode_v2 as candidate


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['contiguous_Marlin_tile_decoder_v2'] is True
    proof=parent.base.read(plan['previous_decode_operation']['path'])
    assert parent.base.sha(plan['previous_decode_operation']['path'])==plan['previous_decode_operation']['sha256']
    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and not proof['all_decode_cost_gates_passed']
    assert not proof['admitted_for_separate_owner_residency_CPU_proof']
    return plan


main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__doc__':__doc__,
    'candidate':candidate,'validate_plan':validate_plan},'main')


if __name__=='__main__':main()
