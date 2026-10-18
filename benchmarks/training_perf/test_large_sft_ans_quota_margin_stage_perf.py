import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_ans_quota_margin_stage_perf as worker


def admission(tmp_path,extra):
    proof=dict(admitted_for_unhashed_stage_screen=True,actual_forward_root_hashes_exact=3456,
        per_document_BF16_gradient_tensors_exact=408,full_model_memory_admitted=False,
        admitted_for_direct_gate_up_raw_down_unhashed_screen=True)
    proof.update(extra)
    path=tmp_path/'debug.json';path.write_text(json.dumps(proof))
    return dict(physical_gpu=3,selected_layer_indices=list(range(20,29)),worker_seconds=600,host_bound_GiB=64,updates=0,
        root_anchor_stride=3,root_hash_debug=False,connections=8,ANS_gate_up_raw_down_stage_proof=True,
        ANS_direct_gate_up_stage_proof=True,ANS_stage_GPU_MLP=[24,25,26,27,28],root_anchor_allocation_stream='copy',
        ANS_Torch_quota_rounding_margin_bytes=32*2**20,
        root_anchor_debug_admission=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


def test_unguarded_direct_debug_receipt_cannot_admit_quota_margin_timing(tmp_path):
    with pytest.raises(KeyError,match='admitted_for_quota_margin32_unhashed_screen'):
        worker.validate_settings(admission(tmp_path,{}))


def test_marked_receipt_with_wrong_applied_margin_is_rejected(tmp_path):
    plan=admission(tmp_path,dict(admitted_for_quota_margin32_unhashed_screen=True,all_raw_down_fields_copied_once=True,
        all1920encoded_record_births_and_retirements_conserved=True,decoded_fields_exact=3840,
        Torch_quota_rounding_margin=dict(source_restored=True,margin_bytes=8*2**20,calls=[{}])))
    with pytest.raises(AssertionError):worker.validate_settings(plan)


def test_unhashed_successor_retains_quota_binding_native_gradients_and_packet_spans():
    changed=worker.source()
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert 'with _selection(worker), anchors.binding(plan,debug=False)' in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed and '_profiles(samples)' in changed
