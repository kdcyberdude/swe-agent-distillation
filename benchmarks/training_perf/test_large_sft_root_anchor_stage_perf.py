import hashlib
import json
import pytest
from benchmarks.training_perf.large_sft_root_anchor_stage_perf import validate_settings


def test_unhashed_stage_needs_pinned_complete_debug_admission(tmp_path):
    path=tmp_path/'admission.json'
    proof=dict(admitted_for_unhashed_stage_screen=True,actual_forward_root_hashes_exact=3456,
        per_document_BF16_gradient_tensors_exact=408,full_model_memory_admitted=False)
    path.write_text(json.dumps(proof))
    plan=dict(physical_gpu=3,selected_layer_indices=list(range(20,29)),worker_seconds=600,host_bound_GiB=64,updates=0,
        root_anchor_stride=3,root_hash_debug=False,connections=8,
        root_anchor_debug_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assert validate_settings(plan) is plan
    path.write_text(json.dumps({**proof,'actual_forward_root_hashes_exact':576}))
    with pytest.raises(AssertionError):validate_settings(plan)
    plan['root_anchor_debug_admission']['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(AssertionError):validate_settings(plan)
