"""Audit exact roots/gradients and raw down traffic for gate/up GPU caches."""
try:
    from . import large_sft_ans_root_fifth_layer_readout as parent
    from .large_sft_ans_gate_up_stage_probe import validate_backend
except ImportError:
    import large_sft_ans_root_fifth_layer_readout as parent
    from large_sft_ans_gate_up_stage_probe import validate_backend


def source():
    original=parent.source()
    seams=[("fields=['root','O'] if index in result['GPU_MLP'] else list(field_widths)",
            "fields=['root','O','down'] if index in result['GPU_MLP'] else list(field_widths)"),
        ('down=total*4*5376*2','down=total*9*5376*2'),
        ("host_bytes+saved+plan['mixed_case']['host_slots']*1024*48384*2==control['unique_host_pool_bytes']",
         "host_bytes+saved+plan['mixed_case']['host_slots']*1024*(48384-5*5376)*2==control['unique_host_pool_bytes']")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent.parent),'__file__':__file__,'__doc__':__doc__}
exec(compile(source(),__file__+':raw_down_once_each_layer','exec'),scope)
operation=scope['readout']


def readout(directory):
    report=operation(directory)
    import json
    result=json.loads((directory/'worker/result.json').read_text())
    validate_backend(result['root_anchor_binding'])
    assert result['unique_host_pool_bytes']==22757769216
    for attempt in result['attempts']:
        for document in attempt['documents']:
            for layer in document['execution']['layers']:
                cache=layer['value_cache']
                if layer['index'] in (24,25,26,27,28):
                    assert cache['GPU_MLP_codec']=='ANS_sign_mantissa_exponent_gate_up_v1'
                    assert cache['GPU_MLP_fields']==['gate','up'] and cache['raw_host_down']
    return {**report,'ANS_native_backend':result['root_anchor_binding']['ANS_field_records'],
        'all_raw_down_fields_copied_once':True,'total_host_bytes_saved_vs_original27':4293918720,
        'additional_host_bytes_saved_vs_same27_root':1717567488,
        'admitted_for_gate_up_raw_down_unhashed_screen':True,
        'full_model_memory_admitted':False,'MFU_qualified':False}
