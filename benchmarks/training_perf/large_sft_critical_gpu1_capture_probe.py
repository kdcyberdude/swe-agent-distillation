"""Same14-output shared-apply trace canary on critical5090 GPU1.

Only device targeting changes. Keep exact native output, eight CPU tags,
six untagged kernels, source/checkpoint/resource guards and original collector.
"""
import inspect

try:
    from . import large_sft_prepared_capture_probe as parent
except ImportError:
    import large_sft_prepared_capture_probe as parent

base=parent.scope['base']
TARGETS=[
    ('torch.cuda.set_device(3)','torch.cuda.set_device(1)'),
    ('torch.cuda.get_device_properties(3)','torch.cuda.get_device_properties(1)'),
    ("plan['GPU_UUIDs'][3]","plan['GPU_UUIDs'][1]"),
    ('props.total_memory,3)','props.total_memory,1)'),
    ('.cuda(3)','.cuda(1)'),
    ('torch.cuda.synchronize(3)','torch.cuda.synchronize(1)'),
    ('rank=3,output=args.output','rank=1,output=args.output'),
    ('torch.cuda.max_memory_reserved(3)','torch.cuda.max_memory_reserved(1)'),
    ("analysis.analyze(base.read(proof['path']),3,range(20,21),8)",
     "analysis.analyze(base.read(proof['path']),1,range(20,21),8)"),
]


def source():
    original=parent.source();changed=original
    for before,after in TARGETS:
        assert before in changed,before
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(TARGETS):inverse=inverse.replace(after,before)
    assert inverse==original
    return changed


def plan_source():
    original=inspect.getsource(parent.validate_plan);before="plan['physical_gpu']==3";after="plan['physical_gpu']==1"
    assert original.count(before)==1
    return original.replace(before,after,1)


plan_scope=dict(parent.validate_plan.__globals__)
exec(compile(plan_source(),__file__+':same_plan_bounds_GPU1','exec'),plan_scope)
validate_plan=plan_scope['validate_plan']
scope={**parent.scope,'validate_plan':validate_plan,'__doc__':__doc__}
exec(compile(source(),__file__+':same_native_capture_canary_GPU1','exec'),scope)
main=scope['main']

if __name__=='__main__':main()
