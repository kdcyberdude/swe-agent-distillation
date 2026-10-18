"""Original all-word/packet/owner controls on additional logical devices2/1."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_probe as parent
    from . import large_sft_ans_current_device_records as records
except ImportError:
    import large_sft_ans_gate_up_direct_probe as parent
    import large_sft_ans_current_device_records as records

fields=SimpleNamespace(**{**vars(parent.fields),'Backend':records.Backend})


def validate(plan):
    assert plan['physical_gpus']==[2,1] and plan['ANS_current_device_only_allocator_proof'] is True
    # Inherit every original field/corpus/budget guard; this distinct proof
    # explicitly changes the two physical devices from the original3/0.
    parent.validate({**plan,'physical_gpus':[3,0]})
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
