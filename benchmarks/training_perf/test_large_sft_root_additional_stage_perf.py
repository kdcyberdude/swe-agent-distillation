import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_root_additional_stage_perf as worker


def test_foreign_stage_proof_cannot_admit_timing(tmp_path):
    proof=dict(physical_gpu=3,selected_layers=list(range(20,29)))
    path=tmp_path/'debug.json';path.write_text(json.dumps(proof))
    plan=dict(physical_gpu=0,selected_layer_indices=list(range(9,20)),worker_seconds=600,host_bound_GiB=64,updates=0,
        root_anchor_stride=3,root_hash_debug=False,connections=8,root_anchor_allocation_stream='copy',root_anchor_additional_stage_proof=True,
        root_anchor_debug_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    with pytest.raises(AssertionError,match='Debug proof belongs to another stage'):worker.validate_settings(plan)


def test_unhashed_stage_keeps_native_gradients_copy_stream_and_packet_spans():
    changed=worker.source()
    assert 'import large_sft_root_anchor_copy_stream_cache as anchors' in changed
    assert 'with anchors.binding(debug=False)' in changed and '_profiles(samples)' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0" in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
    assert 'actual_SFT_FLOPs_credited=0' in changed
