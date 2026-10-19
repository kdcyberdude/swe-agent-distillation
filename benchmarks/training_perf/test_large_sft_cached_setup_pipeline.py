from contextlib import contextmanager

from benchmarks.training_perf import large_sft_cached_setup_pipeline as candidate


def test_real_wrapper_keeps_parent_and_reports_only_after_cache_restoration(monkeypatch,tmp_path):
    events=[]
    @contextmanager
    def binding():
        proof=dict(closed=False);events.append('enter')
        try:yield proof
        finally:proof['closed']=True;events.append('restore')
    def parent(plan,output):
        events.append('original worker')
        candidate.base.write(output/'rank2.result.json',dict(complete=True,original_work=True))
    monkeypatch.setenv('LOCAL_RANK','2')
    monkeypatch.setattr(candidate.cache,'binding',binding)
    monkeypatch.setattr(candidate.parent,'rank_main',parent)
    candidate.rank_main({},tmp_path)
    report=candidate.base.read(tmp_path/'rank2.result.json')
    assert events==['enter','original worker','restore']
    assert report==dict(complete=True,original_work=True,immutable_setup_cache=dict(closed=True))
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan
