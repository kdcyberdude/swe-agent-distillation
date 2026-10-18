import hashlib
import json

import pytest

from benchmarks.training_perf import large_sft_ans_input_reuse_root_cache as cache
from benchmarks.training_perf import large_sft_ans_input_reuse_stage_probe as worker


@pytest.mark.parametrize('raises',[False,True])
def test_input_backend_restores_all_nested_bindings_on_success_and_failure(raises):
    base=cache.parent.parent.base
    before=(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    proof={}
    try:
        with cache.binding({}) as proof:
            assert cache.parent.records is cache.records
            assert cache.parent.parent.parent.records.Backend is cache.reuse.Backend
            assert base.BOUND and 'down' in dict(base.host_fields(20,24,True))
            if raises:raise RuntimeError('stage failure')
    except RuntimeError:
        assert raises
    assert proof['input_reuse_backend_source_restored']
    assert before==(cache.parent.records,cache.parent.parent.records,cache.parent.parent.parent.records.Backend,
        base.host_fields,base.cache.Cache.put,base.Roots.read_encoded)
    assert not base.BOUND


def test_stage_preserves_quota_exact_roots_native_gradients_and_debug_storage():
    changed=worker.source()
    assert 'import large_sft_ans_input_reuse_root_cache as anchors' in changed
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert 'with _selection(worker), anchors.binding(plan,debug=True)' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456" in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed


def test_failed_or_changed_operation_proof_cannot_admit_stage(tmp_path):
    path=tmp_path/'operation.json';path.write_text(json.dumps(dict(admitted_for_same_cap_reused_input_stage_debug=False)))
    ref=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(AssertionError):worker.operation(ref)
    path.write_text('{}')
    with pytest.raises(AssertionError):worker.operation(ref)
