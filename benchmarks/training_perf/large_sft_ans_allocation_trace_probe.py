"""Trace native callback owners during the unchanged direct record proof."""
import json
from types import FunctionType

try:
    from . import large_sft_ans_gate_up_direct_probe as parent
    from . import large_sft_ans_allocation_trace as lifetime
    from . import large_sft_ans_probe as base
except ImportError:
    import large_sft_ans_gate_up_direct_probe as parent
    import large_sft_ans_allocation_trace as lifetime
    import large_sft_ans_probe as base


def validate(plan):
    parent.validate(plan)
    assert plan['ANS_callback_lifetime_trace'] is True
    return plan


def run(plan,output):
    with lifetime.binding() as (trace,proof):
        parent.run(plan,output)
    report=trace.report()
    result=json.loads((output/'result.json').read_text())
    assert result['complete'] and result['passed'] and proof['source_restored']
    assert report['all_callback_owners_closed'] and report['live_requested_bytes']==0
    allocators=[row['proof']['native_device_allocator'] for row in result['backends']]
    assert report['allocation_calls']==sum(row['allocation_calls'] for row in allocators)
    assert report['peak_live_requested_bytes']==max(row['peak_live_requested_bytes'] for row in allocators)
    assert {(row['device'],row['stream']) for row in report['events']}=={(3,0),(0,0)}
    base.write(output/'allocator_lifetime_trace.json',{**report,**proof})
    result['callback_lifetime_trace']=dict(path=str(output/'allocator_lifetime_trace.json'),
        sha256=base.sha(output/'allocator_lifetime_trace.json'),source_restored=True)
    base.write(output/'result.json',result)


main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'validate':validate,'run':run,
    '__file__':__file__,'__doc__':__doc__},'main')


if __name__=='__main__':main()
