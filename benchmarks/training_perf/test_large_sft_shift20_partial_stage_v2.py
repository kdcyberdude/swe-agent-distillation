import json

import pytest

from benchmarks.training_perf import large_sft_shift20_partial_stage_v2 as worker
from benchmarks.training_perf import large_sft_ans_torch_allocator as allocation


def backend_proof():
    ledger=allocation.Ledger();ledger.acquire(1);ledger.streams.add((0,0));ledger.release(1)
    row=dict(encoded_records=2304,decoded_fields=4608,decode_batches=2304,retained_GPU_fields=['gate','up'],raw_host_field='down',
        discarded_encoded_down_bytes=0,transient_three_field_encoder=False,maximum_pending_owners=1,retired_owners=4608,all_owners_closed=True,
        native_allocator_device_policy='backend_current_device_only',native_allocator_constructor_policy='single_current_device0to5',
        native_device_allocator={**ledger.report(),'restored':True})
    return dict(ANS_source_binding_restored=True,gate_up_backend_and_host_layout_restored=True,direct_gate_up_backend_source_restored=True,
        current_device_backend_source_restored=True,ANS_field_records=row)


@pytest.mark.parametrize('serialized',[False,True])
def test_real_ledger_stream_representation_passes_before_or_after_json(serialized):
    proof=backend_proof();original=proof['ANS_field_records']['native_device_allocator']['device_streams']
    assert original==[(0,0)] and original!=[[0,0]]
    if serialized:proof=json.loads(json.dumps(proof))
    worker.validate_backend(proof,dict(physical_gpu=0))
    assert original==[(0,0)]


def test_normalization_does_not_weaken_original_device_stream_or_count_guards():
    for streams in ([],[(1,0)],[(0,7)],[(0,0),(0,7)]):
        proof=backend_proof();proof['ANS_field_records']['native_device_allocator']['device_streams']=streams
        with pytest.raises(AssertionError):worker.validate_backend(proof,dict(physical_gpu=0))
    proof=backend_proof();proof['ANS_field_records']['native_device_allocator']['live_requested_bytes']=1
    with pytest.raises(AssertionError):worker.validate_backend(proof,dict(physical_gpu=0))


def test_closed_backend_evidence_is_written_before_any_post_validation_assertion():
    source=worker.source()
    assert source.index('backend_metadata_preserved_before_validation=True')<source.index('_validate_backend(binding,plan)')
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
