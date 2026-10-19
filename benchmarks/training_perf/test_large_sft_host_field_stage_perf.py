from benchmarks.training_perf import large_sft_host_field_stage_perf as stage


def test_only_hashes_disabled_and_original_gradients_quota_and_lookahead_retained():
    source=stage.source()
    assert 'with anchors.binding(debug=False)' in source and 'with anchors.binding(debug=True)' not in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0" in source
    assert "sum(row['calls'] for row in lookahead['contexts'])==_root_checks(plan)" in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert "report['root_anchor_packet_profile']=_profiles(samples)" in source
    assert source.index('with _packet_profile')<source.index('with anchors.binding')<source.index('with _lookahead_binding')
