import json
from types import SimpleNamespace

import pytest

import inference_adk_31b_concurrency_audit as audit


@pytest.mark.parametrize('parent_exit,passed',[(0,True),(0,False),(1,False)])
def test_cpu_closure_retains_failures_and_never_qualifies_or_admits_GPU(tmp_path,monkeypatch,parent_exit,passed):
    job=tmp_path/'job';job.mkdir();(job/'receipt.json').write_text(json.dumps(dict(exit_code=parent_exit,timed_out=False)))
    records=tmp_path/'records';(records/'preparation').mkdir(parents=True);retained=[];calls=[]
    monkeypatch.setattr(audit,'JOB',job);monkeypatch.setattr(audit,'RECORDS',records);monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    def runpy(path):
        if path.endswith('retain_inference_evidence.py'):return dict(retain=lambda *a:retained.append(a))
        calls.append(path);(records/'preparation/31b_concurrency2_canary_closed_audit_v2.json').write_text(json.dumps(dict(short_canary_passed=passed,completed_responses=24 if passed else 2)))
        return {}
    monkeypatch.setattr(audit.runpy,'run_path',runpy);args=SimpleNamespace(output=tmp_path/'out')
    if parent_exit:
        with pytest.raises(ValueError,match='did not close'):audit.run(args)
        assert not calls
    else:
        result=audit.run(args);assert result['short_canary_passed']==passed and not result['full_quality_qualified'] and result['GPU_successors_admitted']==0
    assert len(retained)==1 and retained[0][0]==job
