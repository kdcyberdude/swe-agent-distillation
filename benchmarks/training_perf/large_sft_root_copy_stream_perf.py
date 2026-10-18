"""Unhashed copy-stream allocation screen after its own closed debug proof."""
import hashlib
import json
from pathlib import Path
try:
    from . import large_sft_root_anchor_stage_perf as parent
except ImportError:
    import large_sft_root_anchor_stage_perf as parent

def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['root_anchor_allocation_stream']=='copy'
    proof=json.loads(Path(plan['root_anchor_debug_admission']['path']).read_text())
    verifier=Path(__file__).with_name('large_sft_root_anchor_copy_stream_readout.py')
    assert proof['source_sha256']==hashlib.sha256(verifier.read_bytes()).hexdigest(),'Copy allocation needs its own debug admission'
    return plan


def source():
    original=parent.source()
    before='import large_sft_root_anchor_cache_v3 as anchors'
    after='import large_sft_root_anchor_copy_stream_cache as anchors'
    assert original.count(before)==1
    changed=original.replace(before,after,1);assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,'validate_settings':validate_settings}
exec(compile(source(),__file__+':same_unhashed_stage_copy_stream_allocation','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
