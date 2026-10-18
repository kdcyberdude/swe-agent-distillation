"""Debug the same root cache with original copy-stream buffer allocation."""
try:
    from . import large_sft_root_anchor_stage_probe_v3 as parent
except ImportError:
    import large_sft_root_anchor_stage_probe_v3 as parent

validate_settings=parent.validate_settings


def source():
    original=parent.source()
    before='import large_sft_root_anchor_cache_v3 as anchors'
    after='import large_sft_root_anchor_copy_stream_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__}
exec(compile(source(),__file__+':same_stage_copy_stream_allocation','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
