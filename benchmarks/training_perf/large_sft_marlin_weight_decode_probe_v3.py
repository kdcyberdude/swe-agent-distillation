"""Same exact-word and fixed-cost canary for the64x32 Marlin decoder."""
from types import FunctionType

try:
    from . import large_sft_marlin_weight_decode_probe as parent
    from . import large_sft_marlin_weight_decode_v3 as candidate
except ImportError:
    import large_sft_marlin_weight_decode_probe as parent
    import large_sft_marlin_weight_decode_v3 as candidate


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['Marlin_64x32_decoder_v3'] is True
    reference=plan['previous_decode_operation']
    assert parent.base.sha(reference['path'])==reference['sha256']
    proof=parent.base.read(reference['path'])
    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and not proof['all_decode_cost_gates_passed']
    return plan


main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__doc__':__doc__,
    'candidate':candidate,'validate_plan':validate_plan},'main')


if __name__=='__main__':main()
