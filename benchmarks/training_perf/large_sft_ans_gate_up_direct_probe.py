"""All-word/actual-packet proof for direct two-field native ANS encoding."""
from types import FunctionType

try:
    from . import large_sft_ans_gate_up_probe as parent
    from . import large_sft_ans_gate_up_direct_records as fields
except ImportError:
    import large_sft_ans_gate_up_probe as parent
    import large_sft_ans_gate_up_direct_records as fields


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_direct_gate_up_record_proof'] is True
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
