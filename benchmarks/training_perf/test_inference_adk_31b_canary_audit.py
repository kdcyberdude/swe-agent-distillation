import json

import pytest

import inference_adk_31b_canary_audit as audit


def test_cpu_successor_wait_has_a_finite_deadline(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.setattr(audit,'RECEIPT',tmp_path/'not_closed.json')
    tick=iter([0,4000])
    with pytest.raises(TimeoutError,match='Bounded canary wait'):
        audit.run(tmp_path/'out',clock=lambda:next(tick),sleep=lambda _:None)


@pytest.mark.parametrize('passed',[False,True])
def test_closed_canary_audit_never_admits_GPU_successors_or_claims_full_quality(tmp_path,monkeypatch,passed):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    receipt=tmp_path/'receipt.json';receipt.write_text('{}')
    monkeypatch.setattr(audit,'RECEIPT',receipt)
    calls=[]
    def run_path(path):
        calls.append(path)
        return dict(audit=lambda:dict(canary_passed=passed))
    monkeypatch.setattr(audit.runpy,'run_path',run_path)
    audit.run(tmp_path/'out')
    result=json.loads((tmp_path/'out/completion.json').read_text())
    assert len(calls)==1 and result['canary_passed']==passed and result['GPU_successors_admitted']==0
    assert not result['full_quality_qualified'] and not result['sustained_50pct_qualified']
