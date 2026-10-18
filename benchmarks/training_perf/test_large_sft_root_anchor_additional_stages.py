import pytest

from benchmarks.training_perf import large_sft_root_anchor_additional_stages as worker


@pytest.mark.parametrize('card,checks',[(0,4224),(4,2688)])
def test_only_retained_stage_geometry_is_accepted(card,checks):
    plan=dict(physical_gpu=card,selected_layer_indices=list(range(*worker.STAGES[card])),
        worker_seconds=600,host_bound_GiB=64,updates=0,root_anchor_stride=3,root_hash_debug=True,
        connections=8,root_anchor_allocation_stream='copy',root_anchor_additional_stage_proof=True)
    assert worker.validate_settings(plan) is plan and worker.root_checks(plan)==checks
    with pytest.raises(AssertionError):worker.validate_settings({**plan,'selected_layer_indices':plan['selected_layer_indices'][:-1]})


def test_other_stages_keep_every_native_control_and_original_cache_binding():
    changed=worker.source()
    assert changed.replace("sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)",
        "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456")==worker.parent.source()
    assert 'import large_sft_root_anchor_copy_stream_cache as anchors' in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
    assert "previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']" in changed
