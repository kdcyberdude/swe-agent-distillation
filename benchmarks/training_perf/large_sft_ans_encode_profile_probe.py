"""Host-phase diagnostics inside the original exact direct-record proof."""
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_ans_gate_up_direct_probe as parent
    from . import large_sft_ans_encode_profile as profile
except ImportError:
    import large_sft_ans_gate_up_direct_probe as parent
    import large_sft_ans_encode_profile as profile

fields=SimpleNamespace(**{**vars(parent.fields),'Backend':profile.Backend})


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_encode_host_phase_profile'] is True
    return plan


run=FunctionType(parent.run.__code__,{**parent.run.__globals__,'fields':fields,
    '__file__':__file__,'__doc__':__doc__},'run')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
