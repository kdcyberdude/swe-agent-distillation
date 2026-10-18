"""Exact native-codec root-cache proofs for two retained critical stages.

Extend the already qualified copy-stream/active-document implementation to
GPU0 layers9..19 and GPU4 layers41..47. Original independent per-stage controls,
caps, documents, native codec, arithmetic and gradient comparisons remain.
No ANS backend, extra cached layer, model update or speed admission.
"""
try:
    from . import large_sft_root_anchor_copy_stream_probe as parent
except ImportError:
    import large_sft_root_anchor_copy_stream_probe as parent

STAGES={0:(9,20),4:(41,48)}


def root_checks(plan):return 2*6*32*len(plan['selected_layer_indices'])


def validate_settings(plan):
    card=plan['physical_gpu']
    assert card in STAGES and plan['selected_layer_indices']==list(range(*STAGES[card]))
    assert plan['worker_seconds']==600 and plan['host_bound_GiB']==64 and plan['updates']==0
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is True and plan['connections']==8
    assert plan['root_anchor_allocation_stream']=='copy'
    assert plan['root_anchor_additional_stage_proof'] is True
    assert root_checks(plan) in (4224,2688)
    return plan


def source():
    original=parent.source()
    before="sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456"
    after="sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)"
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_root_checks':root_checks}
exec(compile(source(),__file__+':same_copy_stream_cache_additional_native_controls','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
