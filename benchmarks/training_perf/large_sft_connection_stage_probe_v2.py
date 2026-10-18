"""Preserve the stage screen while querying its narrowed CUDA device correctly.

The inherited bootstrap exposes only the selected physical GPU and uses logical
device zero. Keep physical identity separate from driver-visible ordinals.
"""
import inspect

try:
    from . import large_sft_connection_stage_probe as parent
    from . import large_sft_work_queue_control_probe as control
except ImportError:
    import large_sft_connection_stage_probe as parent
    import large_sft_work_queue_control_probe as control


def stage_context_resources(torch,driver,physical):
    assert physical==3 and torch.cuda.device_count()==1
    logical=torch.cuda.current_device();assert logical==0
    rows=control.context_resources(torch,[logical],driver)
    return [{**row,'physical_gpu':physical,'logical_device':logical} for row in rows]


def source():
    original=inspect.getsource(parent.main)
    before='context_resources(torch,[3],driver)'
    after="_stage_context_resources(torch,driver,plan['physical_gpu'])"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


_scope={**vars(parent),'__file__':__file__,'__doc__':__doc__,
    '_stage_context_resources':stage_context_resources}
exec(compile(source(),__file__+':correct_narrowed_device_query','exec'),_scope)
main=_scope['main']


if __name__=='__main__':main()
