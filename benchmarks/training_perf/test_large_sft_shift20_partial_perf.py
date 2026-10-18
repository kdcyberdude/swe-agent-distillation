import pytest

from benchmarks.training_perf import large_sft_shift20_partial_perf as worker


def recovery():
    plan=dict(physical_gpu=0,selected_layer_indices=list(range(9,21)),partial_GPU_MLP=[13,14,15,16,18,19],GPU_cap_bytes=28*2**30)
    proof=dict(physical_gpu=0,selected_layers=plan['selected_layer_indices'],GPU_MLP=plan['partial_GPU_MLP'],
        admitted_for_metadata_preserving_unhashed_screen=True,queue_job_successful=False,terminal_exit_code_preserved=1,
        actual_native_device_stream_values_unavailable=True,successor_must_preserve_and_validate_complete_native_backend_metadata=True,
        callback_counts_and_closure_assertions_passed_before_representation_failure=True,actual_forward_root_hashes_exact=4608,
        per_document_BF16_gradient_tensors_exact=528,all_cumulative_context_reports_joined_to_original_frozen_recycle_policy=True,
        all_host_fields_copied_once=True,original_combined_GPU_cap_bytes=28*2**30,peak_Torch_reserved_plus_external_bytes=27*2**30,
        full_model_memory_admitted=False,MFU_qualified=False)
    return proof,plan


def test_foreign_or_incomplete_recovery_does_not_admit_timing():
    proof,plan=recovery();worker.validate_recovery(proof,plan)
    for key,value in [('physical_gpu',3),('selected_layers',list(range(21,29))),('GPU_MLP',[25,26,27,28]),
        ('actual_forward_root_hashes_exact',0),('per_document_BF16_gradient_tensors_exact',0),
        ('successor_must_preserve_and_validate_complete_native_backend_metadata',False),
        ('peak_Torch_reserved_plus_external_bytes',28*2**30+1),('queue_job_successful',True)]:
        with pytest.raises(AssertionError):worker.validate_recovery({**proof,key:value},plan)


def test_unhashed_entry_preserves_complete_native_evidence_and_gradients():
    source=worker.source()
    assert 'with anchors.binding(plan,debug=False)' in source
    assert 'worker.stage.parent.mixed.Stage,worker.stage.memory' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0" in source
    assert source.index('backend_metadata_preserved_before_validation=True')<source.index('_validate_backend(binding,plan)')
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert '_profiles(samples)' in source and 'actual_SFT_FLOPs_credited=0' in source
