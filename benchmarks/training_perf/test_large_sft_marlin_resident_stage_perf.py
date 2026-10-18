import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_marlin_resident_stage_perf as worker


def test_foreign_owner_proof_rejects_timing(monkeypatch,tmp_path):
    monkeypatch.setattr(worker.parent,'validate_settings',lambda p:p)
    proof=dict(physical_gpu=3,selected_layers=list(range(21,29)))
    p=tmp_path/'proof.json';p.write_text(json.dumps(proof))
    plan=dict(root_hash_debug=False,physical_gpu=0,selected_layer_indices=list(range(9,21)),
        root_anchor_debug_admission=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    with pytest.raises(AssertionError,match='another stage'):worker.validate_settings(plan)


def test_unhashed_entry_keeps_native_gradients_quota_owner_and_complete_profile():
    source=worker.source()
    assert 'with anchors.binding(debug=False)' in source and '_profiles(samples)' in source
    assert 'import large_sft_marlin_resident_stage_worker as worker' in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==0" in source
    assert source.index("report['root_anchor_binding']=binding")<source.index('_profiles(samples)')
