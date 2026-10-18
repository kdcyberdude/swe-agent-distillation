"""Bounded fifth cached layer proof under the original GPU3 stage cap.

Layer24 joins25..28 in exact ANS device storage; host fields shrink by its MLP
width. Arithmetic, documents, root hashes and native gradient controls stay
fixed. Fit is unproved until execution; failures must remain retained.
"""
from contextlib import contextmanager

try:
    from . import large_sft_ans_root_anchor_stage_probe as parent
except ImportError:
    import large_sft_ans_root_anchor_stage_probe as parent


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['ANS_fifth_layer_proof'] is True and plan['ANS_stage_GPU_MLP']==[24,25,26,27,28]
    return plan


@contextmanager
def selection(worker):
    pipeline=worker.parent.pipeline
    original=pipeline.GPU_MLP
    assert set(original)&set(range(20,29))=={25,26,27,28}
    changed=tuple(sorted(set(original)|{24}))
    pipeline.GPU_MLP=changed
    try:yield
    finally:
        assert pipeline.GPU_MLP is changed
        pipeline.GPU_MLP=original


def validate_backend(proof):
    assert proof['ANS_source_binding_restored']
    row=proof['ANS_field_records']
    assert row['encoded_records']==1920 and row['decoded_fields']==5760
    assert row['maximum_pending_owners']<=2 and row['all_owners_closed']
    allocator=row['native_device_allocator']
    assert allocator['allocation_calls']>0 and allocator['restored'] and allocator['live_requested_bytes']==0


def source():
    original=parent.source()
    seams=[('with anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)',
        'with _selection(worker), anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)'),
        ("    assert previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']",
         "    assert previous['selected_layers']==report['selected_layers']\n"
         "    assert previous['GPU_MLP']==[25,26,27,28] and report['GPU_MLP']==[24,25,26,27,28]")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_validate_backend':validate_backend,'_selection':selection}
exec(compile(source(),__file__+':same_stage_only_extra_layer24_cache','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
