"""Fresh2/1 all-word proof with the selected-device allocator constructor."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_current_device_probe as parent
    from . import large_sft_ans_current_device_records_v2 as records
except ImportError:
    import large_sft_ans_current_device_probe as parent
    import large_sft_ans_current_device_records_v2 as records

fields=SimpleNamespace(**{**vars(parent.fields),'Backend':records.Backend})


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_current_device_allocator_factory_v2'] is True
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
