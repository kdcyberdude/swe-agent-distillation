"""Same bounded actual-gradient FP64/cost screen for128x64 eight-warp reuse.

Change only the fused operation import. Retain four actual M468 inputs, labeled
repeated-row M1024 proxies, both GPU types and every original numerical/cost gate.
"""
import inspect

try:
    from . import large_sft_marlin_fused_vjp_probe as parent
except ImportError:
    import large_sft_marlin_fused_vjp_probe as parent

base=parent.base
POLICY=parent.POLICY
validate_plan=parent.validate_plan


def source():
    original=inspect.getsource(parent.main)
    before='large_sft_marlin_fused_vjp as fused';after='large_sft_marlin_fused_vjp_reuse as fused'
    assert original.count(before)==2
    changed=original.replace(before,after)
    assert changed.replace(after,before)==original
    return changed


scope={**vars(parent),'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_screen_with_reuse_operation','exec'),scope)
main=scope['main']

if __name__=='__main__':main()
