import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from benchmarks.training_perf import inference_mirage_functional as quality


def test_policy_and_effective_worker_guards():
    small=dict(model='small')
    assert quality.policy(small,'gsm8k',32000,42)==dict(temperature=0.,seed=42,max_tokens=512)
    assert quality.policy(small,'humaneval',32700,42)['max_tokens']==68
    qwen=quality.policy(dict(model='qwen'),'gsm8k',30000,43)
    assert qwen['max_tokens']==2768 and qwen['temperature']==1 and qwen['top_k']==20
    rows=[dict(uuid=str(i),hits={},worker_class='ActualWorker',enabled=True) for i in range(6)]
    class LLM:
        def collective_rpc(self,*a,**kw):return rows
    assert len(quality.toggle(LLM(),dict(workers=6,worker_class='ActualWorker'),True))==6
    rows[0]['worker_class']='ShadowedWorker'
    try:quality.toggle(LLM(),dict(workers=6,worker_class='ActualWorker'),True)
    except ValueError:pass
    else:raise AssertionError('Wrong effective worker accepted')


def test_full_pair_coverage_and_no_native_correct_loss(monkeypatch):
    with TemporaryDirectory() as temp:
        root=Path(temp);generation=root/'generation';generation.mkdir()
        spec=dict(model='large',shards=1,seeds=[42],generation_outputs=[str(generation)],engine_config={},datasets=[])
        source=root/'spec.json';source.write_text(json.dumps(spec));digest=quality.sha(source)
        data=dict(gsm8k=[dict(question='Q',answer='#### 7')],retrieval=[dict(question='R',answer='#### 8')])
        monkeypatch.setattr(quality,'datasets',lambda s:data)
        monkeypatch.setattr(quality,'full_contract',lambda s:None)
        (generation/'completion.json').write_text(json.dumps(dict(completed=True,spec_sha256=digest,shard=0)))
        (generation/'provenance.json').write_text(json.dumps(dict(config={})))
        requests=[];replies=[]
        for v in ('native','mirage'):
            for k,answer in [('gsm8k',7),('retrieval',8)]:
                r=dict(variant=v,seed=42,dataset=k,index=0,prompt_token_ids=[1],sampling=quality.policy(spec,k,1,42))
                requests.append(r);replies.append(dict(**r,text=f'#### {answer if v=="native" or k=="retrieval" else 0}',finish_reason='stop'))
        (generation/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in requests))
        (generation/'outputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in replies))
        args=SimpleNamespace(spec=source,output=root/'grade');quality.grade(args,spec)
        result=json.loads((args.output/'summary.json').read_text())
        assert not result['paired_no_regression_on_this_corpus']
        assert result['native_correct_candidate_incorrect']==[[42,'gsm8k',0]]
        (generation/'outputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in replies[:-1]))
        try:quality.grade(SimpleNamespace(spec=source,output=root/'incomplete'),spec)
        except ValueError:pass
        else:raise AssertionError('Missing paired output accepted')


def test_full_contract_rejects_a_declared_subset():
    with TemporaryDirectory() as temp:
        source=Path(temp)/'policy.json';rows=[dict(name='gsm8k',count=1)]
        source.write_text(json.dumps(dict(datasets=rows)))
        try:quality.full_contract(dict(policy=str(source),policy_sha256=quality.sha(source),datasets=rows,model='large',seeds=[42]))
        except ValueError:pass
        else:raise AssertionError('Subset promoted as full functional qualification')
