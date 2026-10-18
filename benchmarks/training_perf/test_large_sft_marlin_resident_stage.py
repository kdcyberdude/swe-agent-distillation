from benchmarks.training_perf import large_sft_marlin_resident_stage as entry


def test_native_stage_operation_keeps_original_code_except_weight_binding():
    worker=entry.worker;source=worker.operation_source()
    assert "operation=plan['marlin_native_decode_operation']" in source
    assert "report['marlin_prepared_only_weights']=weight_cache.report()" in source
    assert 'dispatch=weight_cache.stats' in source
    assert worker._run.__code__ is worker.stage._run.__code__
    assert worker._run.__globals__['stage'].two_documents is worker.operation
    assert worker.stage._run.__globals__['stage'].two_documents is worker.stage.operation


def test_entry_keeps_actual_root_hashes_native_gradients_copy_stream_and_quota():
    source=entry.source()
    assert 'import large_sft_root_anchor_copy_stream_cache as anchors' in source
    assert 'with anchors.binding(debug=True)' in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert "report['GPU_MLP']==_FULL[plan['physical_gpu']]" in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)" in source
