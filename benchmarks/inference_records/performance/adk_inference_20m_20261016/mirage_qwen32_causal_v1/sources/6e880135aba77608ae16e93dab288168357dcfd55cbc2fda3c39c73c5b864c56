import copy

from benchmarks.training_perf.inference_mirage_qwen_causal import counter_delta,equality,selector


def test_frozen_equality_rejects_drift_missing_steps_and_nonfinite():
    row=dict(token_ids=[1,2],logprobs=[{'1':-.1,'2':-.2},{'1':-.1,'2':-.2}])
    assert equality([row],[copy.deepcopy(row)])[0]['passed']
    for change in ('drift','missing','nonfinite','different_topk'):
        bad=copy.deepcopy(row)
        if change=='drift':bad['logprobs'][0]['1']+=.001
        if change=='missing':bad['logprobs'].pop()
        if change=='nonfinite':bad['logprobs'][0]['1']=float('nan')
        if change=='different_topk':bad['logprobs'][0]['3']=bad['logprobs'][0].pop('2')
        assert not equality([row],[bad])[0]['passed']


def test_selector_rejects_shadowed_or_missing_worker_state():
    class Fake:
        def __init__(self,rows):self.rows=rows
        def collective_rpc(self,method,args):
            assert method=='mirage_quality_set' and args==(True,)
            return self.rows
    rows=[dict(uuid=str(i),enabled=True,worker_class='QwenMirageQualityWorker',hits={'op':2}) for i in range(6)]
    assert len(selector(Fake(rows),True))==6
    for bad in (rows[:5],rows[:5]+[rows[0]],copy.deepcopy(rows)):
        if len(bad)==6 and len({r['uuid'] for r in bad})==6:bad[0]['enabled']=False
        try:selector(Fake(bad),True)
        except ValueError:pass
        else:raise AssertionError('Unsafe worker selector accepted')
    try:counter_delta({'gpu':{'op':3,'other':0}},{'gpu':{'op':2,'other':5}})
    except ValueError:pass
    else:raise AssertionError('Counter reset accepted')
