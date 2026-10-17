import copy
import json
from types import SimpleNamespace

import pytest

import inference_adk_layout_screen_v2 as screen


def fixture(tmp_path):
    data=tmp_path/'histories.json';data.write_text(json.dumps(dict(sessions=[dict(turns=[dict(prompt_token_ids=[1]) for _ in range(3)]) for _ in range(6)])))
    choice=dict(token_ids=[1]*128,logprobs=dict(top_logprobs=[{'token_id:1':-.2}]*128))
    rows=[dict(session=i,turn=t,reply=dict(choices=[copy.deepcopy(choice)],usage=dict(completion_tokens=128,prompt_tokens=1,prompt_tokens_details=dict(cached_tokens=0)))) for t in range(3) for i in range(6)]
    result=tmp_path/'result.json';result.write_text(json.dumps(dict(wall_seconds=10,responses=rows)))
    complete=tmp_path/'completion.json';complete.write_text(json.dumps(dict(completed=True,summary=dict(ADK_actor_executed=False))))
    provenance=tmp_path/'provenance.json';provenance.write_text(json.dumps(dict(spec=dict(data_sha256=screen.sha(data),image_id='image',overrides={}))))
    spec=dict(data=str(data),data_sha256=screen.sha(data),image_id='image',overrides={},native_before_reuse=dict(
        result=str(result),completion=str(complete),provenance=str(provenance),source_sha256={str(p):screen.sha(p) for p in (result,complete,provenance)}),
        layouts=[dict(name='weighted',pipeline_parallel=3,partition=[12,12,36],port=20301),
            dict(name='pair',pipeline_parallel=1,port=20302,gpu_uuids=['GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-1738707b-dfa6-96df-839a-a291d4272011']),
            dict(name='native_after',pipeline_parallel=3,port=20303)])
    return spec,rows


def test_reuses_only_pinned_control_and_limits_pair_visibility(tmp_path,monkeypatch):
    spec,rows=fixture(tmp_path);seen=[]
    def run(args,settings,configure):
        benchmark=SimpleNamespace(docker_command=lambda:['docker','run','-e','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5','--entrypoint','python3'])
        configure(benchmark);command=benchmark.docker_command();seen.append((args.output.name,settings,command))
        args.output.mkdir();directory=args.output/'run';(directory/'layout_screen').mkdir(parents=True)
        (args.output/'campaign_location.json').write_text(json.dumps(dict(directory=str(directory))))
        candidate=copy.deepcopy(rows)
        if args.output.name=='pair':candidate[0]['reply']['choices'][0]['token_ids'][0]=2
        (directory/'layout_screen/result.json').write_text(json.dumps(dict(wall_seconds=10 if args.output.name=='native_after' else 5,responses=candidate)))
    monkeypatch.setattr(screen.native,'run',run)
    args=SimpleNamespace(spec=tmp_path/'spec.json',output=tmp_path/'out');screen.run(args,spec)
    result=json.loads((args.output/'comparison.json').read_text())
    assert [r[0] for r in seen]==['weighted','pair','native_after']
    assert [r[1]['overrides']['port'] for r in seen]==[20301,20302,20303]
    assert seen[1][1]['overrides']['reserved_two_gpu_screen'] is True
    assert 'CUDA_VISIBLE_DEVICES='+','.join(spec['layouts'][1]['gpu_uuids']) in seen[1][2]
    assert result['comparisons']['weighted']['conservative_gain']==2
    assert result['comparisons']['pair']['conservative_gain'] is None


def test_duplicate_ports_fail_before_any_model_startup(tmp_path,monkeypatch):
    spec,_=fixture(tmp_path);spec['layouts'][1]['port']=spec['layouts'][0]['port']
    monkeypatch.setattr(screen.native,'run',lambda *a,**kw:pytest.fail('Started model with duplicated ports'))
    with pytest.raises(ValueError,match='distinct preflight port'):
        screen.run(SimpleNamespace(spec=tmp_path/'spec.json',output=tmp_path/'out'),spec)
