from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_marlin_resident_pipeline as worker


def test_actual_rank_dispatch_has_shifted_owners_and_only_one_backward_binding():
    source=worker.source();inverse=source
    for before,after in reversed(worker.SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==worker.parent.source()
    assert worker._worker.__globals__['schedule'].STAGES==worker.STAGES
    assert worker._worker.__globals__['_resident'] is worker.resident
    assert worker._worker.__globals__['_make_execution'] is worker.make_execution
    assert worker.make_execution.__globals__['GPU_MLP']==worker.GPU_MLP
    assert source.count('contexts.enter_context(_resident.binding(')==1
    assert 'prepared.binding(' not in source and '_vjp_binding' not in source
    assert 'original.mean_allreduce(torch,dist,policy,enabled=True)' in source
    assert 'p.grad.mul_(min(1.,1./norm))' in source and 'optimizer.step();_record_optimizer' in source
    assert 'from large_sft_replicated_state_export import export_training_state' in source
    assert '(effective_cap-external_KV-_quota_margin)/props.total_memory' in source
    assert source.index("os.environ['CUDA_DEVICE_MAX_CONNECTIONS']='8'")<source.index('    import torch\n')
    assert [sum(first<=i<last for _,first,last in worker.STAGES) for i in range(60)]==[1]*60


def test_execution_uses_native_mixed_stage_and_restored_caches(monkeypatch):
    captured={}
    def overlap(*args):
        captured['args']=args
        return SimpleNamespace(position_proof={'actual':True},runtime=SimpleNamespace(input_buffers=[],output_buffers=[]))
    monkeypatch.setattr(worker.parent.training,'Overlap',overlap)
    monkeypatch.setitem(worker.make_execution.__globals__,'programs',lambda plan:({},[{}]*6))
    scope=dict(plan={},stage_index=1,torch=object(),dist=object(),policy=object(),native=object(),
        indices=list(range(9,21)),positions=object(),report={})
    worker.make_execution(scope)
    assert captured['args'][-1]==[13,14,15,16,18,19]
    assert scope['report']['all_wire_buffers_expandable']


def test_root_binding_precedes_worker_and_closes_before_result(tmp_path,monkeypatch):
    active=[]
    @contextmanager
    def roots(*,debug):
        assert debug is False;active.append('roots');proof={'restored':False}
        yield proof
        active.pop();proof['restored']=True
    @contextmanager
    def setup():
        active.append('setup');yield {'setup':True};active.pop()
    monkeypatch.setattr(worker.anchors,'binding',roots)
    monkeypatch.setattr(worker.parent.parent.parent.parent.setup_worker.cache,'binding',setup)
    def run(plan,output):
        assert active==['roots','setup']
        worker.base.write(output/'rank0.result.json',{'complete':True})
    monkeypatch.setattr(worker,'_worker',run);monkeypatch.setenv('LOCAL_RANK','0')
    worker.rank_main({},tmp_path)
    assert active==[] and worker.base.read(tmp_path/'rank0.result.json')['root_anchor_binding']['restored']


def test_changed_training_objective_rejected_before_new_admissions(monkeypatch):
    previous={'operation':{'global_target_tokens':2027}}
    monkeypatch.setattr(worker,'reference',lambda ref:previous)
    monkeypatch.setattr(worker.control,'validate_plan',lambda plan:plan)
    with pytest.raises(AssertionError,match='recipe change'):
        worker.validate_plan({'prepared_only_control_plan':{},'operation':{'global_target_tokens':2028}})


def test_work_audit_uses_actual_root_fields_and_shared_slot_capacity():
    source=worker.audit_source()
    assert "width=sum(w for _,w in _host_fields(first,layer['index'],GPU_MLP))" in source
    assert '_check_host(cache,width,rank)' in source
    assert 'check_trajectory(plan,result,row,repetition)' in source
    assert 'check_storage(cache,' in source
    compile(source,'audit','exec')
