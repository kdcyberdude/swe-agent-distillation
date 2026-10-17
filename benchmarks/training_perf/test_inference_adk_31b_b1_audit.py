import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_b1_audit as controller


@pytest.mark.parametrize('state',['full','partial','failed'])
def test_terminal_audit_preserves_partial_failure_and_never_admits_GPU(tmp_path,monkeypatch,state):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');job=tmp_path/'job';job.mkdir();records=tmp_path/'records'
    (records/'preparation').mkdir(parents=True);(job/'worker').mkdir();run=tmp_path/'run';run.mkdir()
    (job/'receipt.json').write_text(json.dumps(dict(exit_code=int(state=='failed'),timed_out=False)))
    (job/'worker/campaign_location.json').write_text(json.dumps(dict(directory=str(run))))
    monkeypatch.setattr(controller,'JOB',job);monkeypatch.setattr(controller,'RECORDS',records);retained=[];audited=[]
    def execute(path):
        if path.endswith('retain_inference_evidence.py'):return dict(retain=lambda src,dst:retained.append((src,dst)))
        audited.append(path);complete=state=='full'
        (records/'preparation/31b_b1_functional_closed_audit_v1.json').write_text(json.dumps(dict(full_quality_qualified=complete,full_corpus_complete=complete,unique_full_examples=1501 if complete else 500)))
    monkeypatch.setattr(controller.runpy,'run_path',execute)
    if state=='failed':
        with pytest.raises(ValueError,match='did not close'):controller.run(SimpleNamespace(output=tmp_path/'out'))
        assert not audited and not (tmp_path/'out/completion.json').exists()
    else:
        result=controller.run(SimpleNamespace(output=tmp_path/'out'));assert result['full_quality_qualified'] is (state=='full')
        assert not result['promoted'] and result['GPU_successors_admitted']==0 and len(audited)==1
    assert [r[0] for r in retained]==[job,run]


def test_nonterminal_attempt_and_GPU_visible_auditor_are_rejected(tmp_path,monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');monkeypatch.setattr(controller,'JOB',tmp_path)
    with pytest.raises(FileNotFoundError):controller.run(SimpleNamespace(output=tmp_path/'out'))
    assert not (tmp_path/'out').exists()
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-x')
    with pytest.raises(ValueError,match='no GPUs'):controller.run(SimpleNamespace(output=tmp_path/'out'))
