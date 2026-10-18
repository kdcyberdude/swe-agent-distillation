"""All-word and overwrite proof for stable ANS wire/input descriptors."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_probe as parent
    from . import large_sft_ans_input_reuse_records as records
except ImportError:
    import large_sft_ans_gate_up_direct_probe as parent
    import large_sft_ans_input_reuse_records as records

fields=SimpleNamespace(**{**vars(parent.fields),'Backend':records.Backend})


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_reused_input_batch_proof'] is True
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
