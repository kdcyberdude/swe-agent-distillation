import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_ans_quota_margin_stage_probe as worker


def fake_torch():
    state={}
    def setter(fraction,device=None):state['fraction']=fraction
    cuda=SimpleNamespace(set_per_process_memory_fraction=setter,
        get_per_process_memory_fraction=lambda device=None:state['fraction'],
        get_device_properties=lambda device=None:SimpleNamespace(total_memory=24*2**30))
    return SimpleNamespace(cuda=cuda)


def test_requested_margin_is_inside_quota_and_original_setter_is_restored():
    torch=fake_torch();original=torch.cuda.set_per_process_memory_fraction;expected=22*2**30-320*2**20
    with worker.quota(torch,expected) as proof:torch.cuda.set_per_process_memory_fraction(expected/(24*2**30))
    assert torch.cuda.set_per_process_memory_fraction is original and proof['source_restored']
    assert proof['calls']==[dict(device=None,original_requested_bytes=expected,lowered_requested_bytes=expected-worker.MARGIN)]


def test_wrong_budget_is_rejected_and_setter_restores_after_exception():
    torch=fake_torch();original=torch.cuda.set_per_process_memory_fraction
    with pytest.raises(AssertionError,match='Unexpected stage quota'):
        with worker.quota(torch,22*2**30) as proof:torch.cuda.set_per_process_memory_fraction(.5)
    assert torch.cuda.set_per_process_memory_fraction is original and proof['source_restored'] and proof['calls']==[]


def test_stage_failure_still_retains_the_applied_margin_and_restores_setter(tmp_path):
    torch=fake_torch();original=torch.cuda.set_per_process_memory_fraction
    memory=SimpleNamespace(slots=lambda _:40,PAGE=2**20)
    expected=22*2**30-40*8*memory.PAGE
    def run(plan,output):
        torch.cuda.set_per_process_memory_fraction(expected/(24*2**30))
        (output/'result.json').write_text(json.dumps(dict(complete=False)))
        raise RuntimeError('original stage failure')
    base=SimpleNamespace(read=lambda path:json.loads(path.read_text()),write=lambda path,value:path.write_text(json.dumps(value)))
    original_worker=SimpleNamespace(parent=SimpleNamespace(parent=SimpleNamespace(mixed=SimpleNamespace(memory=memory))),base=base,run=run)
    plan=dict(selected_layer_indices=list(range(20,29)),mixed_case=dict(page_mapping=[]))
    guarded=worker.guarded_worker(torch,original_worker,plan)
    with pytest.raises(RuntimeError,match='original stage failure'):guarded.run(plan,tmp_path)
    proof=json.loads((tmp_path/'result.json').read_text())['Torch_quota_rounding_margin']
    assert proof['source_restored'] and proof['calls'][0]['lowered_requested_bytes']==expected-worker.MARGIN
    assert torch.cuda.set_per_process_memory_fraction is original and guarded.base is base


def test_margin_worker_keeps_the_exact_root_and_native_gradient_controls():
    changed=worker.source()
    assert 'worker=_guarded_worker(torch,worker,plan)' in changed
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==3456" in changed
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in changed
