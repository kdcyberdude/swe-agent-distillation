import copy
import io
import json
from types import SimpleNamespace

import pytest

from benchmarks.training_perf.inference_adk_mirage_campaign import configure,execution_delta
from benchmarks.training_perf import inference_adk_mirage_campaign as module


def test_actual_graph_counters_require_work_on_stable_six_gpu_bindings():
    before=[dict(uuid=str(i),hits={'kernel':10} if i==5 else {},layers=[]) for i in range(6)]
    with pytest.raises(ValueError,match='No actual'):
        execution_delta(before,before)
    after=copy.deepcopy(before);after[5]['hits']['kernel']=15
    assert execution_delta(before,after)['5']=={'kernel':5}
    after[5]['hits']['kernel']=9
    with pytest.raises(ValueError,match='reset'):
        execution_delta(before,after)
    with pytest.raises(ValueError,match='all six'):
        execution_delta(before,after[:-1])


def test_mounts_preserve_native_image_and_campaign_entrypoint(tmp_path):
    command=['docker','run','--entrypoint','python3','native-image','runtime.py','serve']
    benchmark=SimpleNamespace(docker_command=lambda *args:command.copy(),campaign=lambda *args:None)
    configure(benchmark,tmp_path)
    actual=benchmark.docker_command({},None,None,None)
    assert actual[actual.index('--entrypoint'):]==command[2:]
    assert f'{tmp_path}:/mirage:ro' in actual
    assert 'ADK_MIRAGE_SPEC=/mirage/spec.json' in actual


def test_native_dp_first_engine_response_keeps_all_worker_receipts(tmp_path,monkeypatch):
    uuids=[u.removeprefix('GPU-') for u in module.UUIDS]
    def collective(request,**kwargs):
        args=json.loads(request.data)['args'];label=args[0].split('/')[-1]
        for uuid in uuids:
            if args[2] and uuid not in args[2].split(','):
                continue
            root=tmp_path/'mirage'/label/('gpu-'+uuid);root.mkdir(parents=True)
            hits={'kernel':11 if label!='before' else 10} if uuid==uuids[-1] else {}
            (root/'report.json').write_text(json.dumps(dict(uuid=uuid,hits=hits,layers=[])))
        return io.StringIO(json.dumps(dict(results=[dict(uuid=uuids[0])])) )
    monkeypatch.setattr(module,'urlopen',collective)
    benchmark=SimpleNamespace(docker_command=lambda *args:[],campaign=lambda *args,**kwargs:dict(completed=1))
    configure(benchmark,tmp_path/'runtime')
    assert benchmark.campaign([],dict(port=8000),tmp_path,None)==dict(completed=1)
    result=json.loads((tmp_path/'mirage/execution.json').read_text())
    assert result['passed'] and result['delta'][uuids[-1]]=={'kernel':1}
