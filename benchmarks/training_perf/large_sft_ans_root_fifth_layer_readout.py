"""Same exact-root audit with precisely one additional MLP host-field removal."""
import inspect

try:
    from . import large_sft_root_anchor_stage_readout as parent
    from .large_sft_ans_root_fifth_layer_probe import validate_backend
except ImportError:
    import large_sft_root_anchor_stage_readout as parent
    from large_sft_ans_root_fifth_layer_probe import validate_backend


def source():
    original=inspect.getsource(parent.readout)
    seams=[("binding['H2D_allocation_stream']=='compute' and binding['copy_waits_for_previous_compute_uses']",
        "binding['H2D_allocation_stream']=='copy' and not binding['copy_waits_for_previous_compute_uses']"),
        ("result['GPU_MLP']==[25,26,27,28]","result['GPU_MLP']==[24,25,26,27,28]"),
        ('gate=total*5*21504*2,up=total*5*21504*2,down=total*5*5376*2',
         'gate=total*4*21504*2,up=total*4*21504*2,down=total*4*5376*2'),
        ("assert host_bytes+saved==control['unique_host_pool_bytes']",
         "assert host_bytes+saved+plan['mixed_case']['host_slots']*1024*48384*2==control['unique_host_pool_bytes']")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent),'__file__':__file__,'__doc__':__doc__}
exec(compile(source(),__file__+':only_layer24_host_MLP_removed','exec'),scope)
operation=scope['readout']


def readout(directory):
    report=operation(directory)
    import json
    result=json.loads((directory/'worker/result.json').read_text())
    validate_backend(result['root_anchor_binding'])
    return {**report,'ANS_native_backend':result['root_anchor_binding']['ANS_field_records'],
        'extra_cached_layer':24,'full_model_memory_admitted':False,'MFU_qualified':False}
