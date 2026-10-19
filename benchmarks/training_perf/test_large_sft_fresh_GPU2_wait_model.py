from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_fresh_GPU2_wait_model as model
from benchmarks.training_perf import large_sft_fresh_GPU2_wait_readout as reader
from benchmarks.training_perf.test_large_sft_overlap_wire_schedule import compiled


def test_all_rank_wait_observation_preserves_execution_training_and_weight_lifetimes():
    assert model.Overlap.__init__.__code__ is model.relay.Overlap.__init__.__code__
    assert model.Overlap.__init__.__globals__['wire'].Runtime is model.waits.Runtime
    assert model.execute.__code__ is model.native_execution.__code__
    assert model.execute.__globals__['GPU_MLP']==model.pilot.GPU_MLP
    assert model.execute.__globals__['training'].Overlap is model.Overlap
    assert model.worker.__code__ is model.pilot.worker.__code__
    for name in ('_record_optimizer','_timed_digest','schedule','_record_trajectory'):
        assert model.worker.__globals__[name] is model.pilot.worker.__globals__[name]
    assert model.native_binding.__wrapped__.__code__ is model.original.__code__
    assert model.native_binding.__wrapped__.__globals__['Cache'] is model.Cache
    assert model.rank_main.__globals__['bound_rank'].__code__ is model.pilot.bound_rank.__code__
    assert model.owned_rank.__globals__['anchors'] is model.pilot.owned_rank.__globals__['anchors']


def test_actual_incoming_capture_is_warm_once_only_and_preserves_original_result(monkeypatch,tmp_path):
    value=torch.ones((1024,21504),dtype=torch.bfloat16)
    class Incoming:
        shape=value.shape;dtype=value.dtype;device=SimpleNamespace(index=2)
        def stride(self):return value.stride()
        def detach(self):return value.detach()
        def ne(self,n):return value.ne(n)
    incoming=Incoming();marker=object();calls=[]
    monkeypatch.setattr(model.pilot.Cache,'matmul',lambda *args:calls.append(args) or marker)
    torch_proxy=SimpleNamespace(bfloat16=torch.bfloat16,isfinite=lambda x:torch.isfinite(value))
    cache=object.__new__(model.Cache);cache.stats=dict(rank=2);cache.capture_open=True;cache.captured={}
    spec=dict(stem='model.language_model.layers.0.mlp.gate_proj',shape=[21504,5376])
    row=dict(repetition=0,phase='B',document=0,start=30720,end=31744)
    monkeypatch.setitem(model.ACTIVE,'output',tmp_path);monkeypatch.setitem(model.ACTIVE,'report',dict(active_overlap_compute=row))
    assert cache.matmul(torch_proxy,incoming,None,spec) is marker
    assert cache.matmul(torch_proxy,incoming,None,spec) is marker
    assert len(cache.captured)==1 and len(calls)==2
    record=next(iter(cache.captured.values()));assert record['actual_compute']==row
    assert record['shape']==[1024,21504] and record['source_stride']==[21504,1]
    assert record['sha256']==model.base.sha(record['path']) and not record['frozen_weights_exported']
    cache.capture_open=False;spec={**spec,'stem':'model.language_model.layers.1.mlp.gate_proj'}
    assert cache.matmul(torch_proxy,incoming,None,spec) is marker and len(cache.captured)==1


def test_diagnostic_plan_rejects_objective_or_cost_change(monkeypatch):
    previous=dict(operation={'targets':2027},cost={'worker_seconds':720},token_GPU_MLP=list(model.pilot.GPU_MLP))
    proof=dict(passed=True,timing_instrumented=True,MFU_qualified=False)
    monkeypatch.setattr(model.pilot.parent.parent,'reference',lambda r:previous if r=='plan' else proof)
    monkeypatch.setattr(model.pilot,'validate_plan',lambda p:{**p,'_checkpoint_identity_verified':'original'})
    plan={**previous,'GPU4_VJP_control_plan':'plan','GPU4_VJP_control_readout':'readout',
        'capture_actual_GPU2_VJP_incomings':True,'all_rank_CPU_request_wait_observation':True}
    assert model.validate_plan(plan)['_checkpoint_identity_verified']=='original'
    for key,value in (('operation',{}),('cost',{'worker_seconds':900}),('all_rank_CPU_request_wait_observation',False)):
        with pytest.raises(AssertionError):model.validate_plan({**plan,key:value})


@pytest.mark.parametrize('mutation',(None,'missing','duplicate','wrong_tail','wrong_rank','infinite','overlap'))
def test_every_all_rank_wire_wait_has_one_closed_ordered_identity(mutation):
    wire=compiled();results=[]
    for rank in range(6):
        rows=[];stage=wire['gpus'].index(rank)
        for repetition in range(3):
            for row in wire['programs'][stage]:
                if row['kind']=='compute':continue
                message=wire['messages'][row['message']];start=float(len(rows)+1)
                rows.append(dict(repetition=repetition,receive=row['kind']=='recv',message=row['message'],peer=row['peer'],
                    start=row['start'],end=row['end'],phase=message['phase'],document=message['document'],
                    CPU_start_monotonic_seconds=start,CPU_stop_monotonic_seconds=start+.5))
        results.append(dict(rank=rank,host_relay_request_waits=rows))
    rows=results[2]['host_relay_request_waits']
    if mutation=='missing':rows.pop()
    if mutation=='duplicate':rows[1]=deepcopy(rows[0])
    if mutation=='wrong_tail':rows[0]['end']=32768
    if mutation=='wrong_rank':results[2]['rank']=4
    if mutation=='infinite':rows[0]['CPU_stop_monotonic_seconds']=float('inf')
    if mutation=='overlap':rows[1]['CPU_start_monotonic_seconds']=rows[0]['CPU_start_monotonic_seconds']
    if mutation is None:
        report=reader.request_waits(results,wire);assert len(report)==18
        assert all(r['CPU_wait_seconds']>0 and not r['physical_transfer_time_proven'] for r in report)
    else:
        with pytest.raises(AssertionError):reader.request_waits(results,wire)


def test_closed_reader_retains_deep_actual_updates_and_immutable_source_audit():
    assert callable(reader.model.relay.parent.parent.programs)
    assert reader.validate_results.__code__ is reader.pilot.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['pilot'].validate_plan is reader.pilot.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_pilot.__globals__['read_model'] is reader.read_model
