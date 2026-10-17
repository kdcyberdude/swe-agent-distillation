import json
from types import SimpleNamespace

import inference_adk_layout_screen as screen


def test_layout_screen_keeps_controls_and_rejects_changed_output(tmp_path,monkeypatch):
    data=tmp_path/'histories.json';data.write_text('{}')
    spec=dict(data=str(data),data_sha256=screen.sha(data),overrides={},layouts=[
        dict(name='native_before',pipeline_parallel=3),
        dict(name='weighted',pipeline_parallel=3,partition=[12,12,36]),
        dict(name='pair',pipeline_parallel=1,gpu_uuids=['GPU-a','GPU-b']),
        dict(name='native_after',pipeline_parallel=3)])
    commands=[]
    def fake_run(args,settings,configure):
        benchmark=SimpleNamespace(docker_command=lambda:['docker','run','-e','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5','--entrypoint','python3'])
        configure(benchmark);commands.append(benchmark.docker_command())
        assert settings['overrides']['tensor_parallel']==2 and settings['overrides']['data_parallel']==1
        args.output.mkdir(parents=True);result=args.output/'run';(result/'layout_screen').mkdir(parents=True)
        (args.output/'campaign_location.json').write_text(json.dumps(dict(directory=str(result))))
        choice=dict(token_ids=[2 if args.output.name=='pair' else 1],logprobs=dict(top_logprobs=[{'token_id:1':-.2}]))
        rows=[dict(reply=dict(choices=[choice],usage=dict(prompt_tokens_details=dict(cached_tokens=0))))]
        (result/'layout_screen/result.json').write_text(json.dumps(dict(wall_seconds=10 if args.output.name.startswith('native') else 5,responses=rows)))
    monkeypatch.setattr(screen.native,'run',fake_run)
    args=SimpleNamespace(spec=tmp_path/'spec.json',output=tmp_path/'out');screen.run(args,spec)
    result=json.loads((args.output/'comparison.json').read_text())
    assert result['native_brackets_match'] and result['comparisons']['weighted']['conservative_gain']==2
    assert not result['comparisons']['pair']['frozen_model_screen_passed'] and result['comparisons']['pair']['conservative_gain'] is None
    assert 'VLLM_PP_LAYER_PARTITION=12,12,36' in commands[1]
    assert 'CUDA_VISIBLE_DEVICES=GPU-a,GPU-b' in commands[2]
    assert commands[0]==commands[3] and all('VLLM_SERVER_DEV_MODE=1' in c for c in commands)
