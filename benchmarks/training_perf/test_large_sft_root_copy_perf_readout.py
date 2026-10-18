import json
import hashlib
import pytest
from benchmarks.training_perf.large_sft_root_copy_perf_readout import readout
from benchmarks.training_perf import large_sft_root_copy_stream_perf as worker


def test_copy_speed_screen_retains_complete_job_admission(tmp_path):
    assert "binding(debug=False)" in worker.source()
    (tmp_path/'receipt.json').write_text(json.dumps(dict(exit_code=1,timed_out=False)))
    with pytest.raises(AssertionError,match='Closed successful'):readout(tmp_path)
    admission=tmp_path/'admission.json'
    admission.write_text(json.dumps(dict(admitted_for_unhashed_stage_screen=True,actual_forward_root_hashes_exact=3456,
        per_document_BF16_gradient_tensors_exact=408,full_model_memory_admitted=False,source_sha256='otherallocatorverifier')))
    plan=dict(physical_gpu=3,selected_layer_indices=list(range(20,29)),worker_seconds=600,host_bound_GiB=64,updates=0,
        root_anchor_stride=3,root_hash_debug=False,connections=8,root_anchor_allocation_stream='copy',
        root_anchor_debug_admission=dict(path=str(admission),sha256=hashlib.sha256(admission.read_bytes()).hexdigest()))
    with pytest.raises(AssertionError,match='own debug admission'):worker.validate_settings(plan)
