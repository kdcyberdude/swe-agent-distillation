import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_ans_input_reuse_stage_perf as worker


def test_unchanged_quota_debug_proof_cannot_admit_new_storage_timing(tmp_path):
    proof=dict(admitted_for_unhashed_stage_screen=True,actual_forward_root_hashes_exact=3456,
        per_document_BF16_gradient_tensors_exact=408,full_model_memory_admitted=False,
        admitted_for_quota_margin32_unhashed_screen=True)
    path=tmp_path/'old.json';path.write_text(json.dumps(proof))
    plan=dict(physical_gpu=3,selected_layer_indices=list(range(20,29)),worker_seconds=600,host_bound_GiB=64,updates=0,
        root_anchor_stride=3,root_hash_debug=False,connections=8,ANS_gate_up_raw_down_stage_proof=True,
        ANS_direct_gate_up_stage_proof=True,ANS_reused_input_stage_proof=True,ANS_stage_GPU_MLP=[24,25,26,27,28],
        root_anchor_allocation_stream='copy',ANS_Torch_quota_rounding_margin_bytes=32*2**20,
        root_anchor_debug_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    with pytest.raises(KeyError,match='admitted_for_reused_input_unhashed_screen'):worker.validate_settings(plan)


def test_unhashed_worker_keeps_quota_native_gradients_packet_spans_and_input_backend():
    changed=worker.source()
    assert 'import large_sft_ans_input_reuse_root_cache as anchors' in changed
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert 'with _selection(worker), anchors.binding(plan,debug=False)' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0" in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed and '_profiles(samples)' in changed
