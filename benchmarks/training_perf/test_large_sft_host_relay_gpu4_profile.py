from copy import deepcopy
import inspect
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_host_relay_wait_profile as waits
from benchmarks.training_perf import large_sft_host_relay_gpu4_profile as worker
from benchmarks.training_perf.test_large_sft_overlap_wire_schedule import compiled


def test_wait_observer_forwards_result_and_records_actual_request_identity(monkeypatch):
    row=dict(message=0,peer=3,start=31744,end=32212)
    runtime=SimpleNamespace(recv_rows=[row],send_rows=[row],receives=0,sends=0,passes=1,
        compiled={'messages':[dict(phase='B',document=2)]},wait_samples=[])
    result=object();calls=[]
    monkeypatch.setattr(waits.parent.Request,'wait',lambda request:calls.append(request) or result)
    clock=iter((4.,5.));monkeypatch.setattr(waits.time,'monotonic',lambda:next(clock))
    request=waits.Request(runtime,object(),True)
    assert request.wait() is result and calls==[request]
    assert runtime.wait_samples==[dict(repetition=1,receive=True,message=0,peer=3,phase='B',document=2,
        start=31744,end=32212,CPU_start_monotonic_seconds=4.,CPU_stop_monotonic_seconds=5.)]


def test_runtime_only_changes_request_construction_and_selects_actual_gpu4(monkeypatch):
    for name in ('irecv','isend'):
        value=getattr(waits.Runtime,name);original=getattr(waits.parent.Runtime,name)
        assert value.__code__ is original.__code__ and value.__globals__['Request'] is waits.Request
    assert waits.Runtime.execute is waits.parent.Runtime.execute
    assert waits.Runtime.message is waits.parent.Runtime.message
    monkeypatch.setattr(waits,'Runtime',lambda *args:'observed')
    monkeypatch.setattr(waits.parent,'Runtime',lambda *args:'original')
    for stage,rank in enumerate((2,0,3,1,4,5)):
        assert waits.runtime(None,None,{'gpus':[2,0,3,1,4,5]},stage)==('observed' if rank==4 else 'original')


def test_profile_preserves_winning_worker_and_changes_only_trace_begin_source():
    assert worker.source().replace(worker.resident.AFTER,worker.resident.BEFORE,1)==worker.parent.parent.source()
    assert worker.begin_source().replace("scope['rank']==4","scope['rank']==3",1)==inspect.getsource(worker.window.begin)
    assert worker.Overlap.__init__.__code__ is worker.parent.Overlap.__init__.__code__
    assert worker.Overlap.__init__.__globals__['wire'].Runtime is waits.runtime
    assert worker._worker.__globals__['_resident'] is worker.parent._worker.__globals__['_resident']
    assert worker._worker.__globals__['_make_execution'] is worker.make_execution
    assert worker._worker.__globals__['_record_stage_profile'] is worker.resident.record_profile
    assert worker._audit.__globals__['validate_plan'] is worker.validate_plan
    assert worker._host.__globals__['_validate'] is worker._audit
    assert worker._traces.__globals__['parent']._validate is worker._audit
    assert worker._traces.__globals__['parent'].parent is worker.parent.parent
    assert worker._traces.__globals__['TRACE_LIMIT']==3*2**30
    assert worker._readout.__globals__['validate_results'] is worker.validate_results
    assert worker.cleanup_ranks.__globals__['__file__']==worker._main.__globals__['__file__']==worker.__file__


def test_cpu_window_preserves_parent_timed_arguments_and_result(monkeypatch):
    events=[];result=object()
    class Capture:
        def CPU_window(self):events.append('window');return self
        def __enter__(self):events.append('enter')
        def __exit__(self,*args):events.append('exit')
    monkeypatch.setattr(worker.parent.Overlap,'timed',lambda self,*args:events.append(args) or result)
    value=object.__new__(worker.Overlap);value.bounded_capture=Capture();value.repetition=1
    operation=object();argument=object()
    assert value.timed('backward',2,24*1024,25*1024,operation,argument) is result
    assert events==['window','enter',('backward',2,24*1024,25*1024,operation,argument),'exit']
    events.clear();value.repetition=0
    assert value.timed('backward',2,24*1024,25*1024,operation,argument) is result
    assert len(events)==1


def test_main_restores_artifact_budget_on_error(monkeypatch):
    original=worker.resident.TRACE_LIMIT
    def fail():
        assert worker.resident.TRACE_LIMIT==3*2**30
        raise ValueError('retain')
    monkeypatch.setattr(worker,'_main',fail)
    with pytest.raises(ValueError,match='retain'):worker.main()
    assert worker.resident.TRACE_LIMIT==original


@pytest.mark.parametrize('field,value',[('operation',{'global_target_tokens':2028}),('cost',{'host_max_ram_gib':180})])
def test_changed_recipe_rejected_before_profile_admission(monkeypatch,field,value):
    old=dict(operation={'global_target_tokens':2027},cost={'host_max_ram_gib':164})
    monkeypatch.setattr(worker.parent.parent,'reference',lambda record:old)
    monkeypatch.setattr(worker.parent,'validate_plan',lambda plan:plan)
    plan=dict(old,artifact_directory='/tmp/profile',job_label='profile',transport_trace_control_plan={});plan[field]=value
    with pytest.raises(AssertionError,match='preserve recipe'):worker.validate_plan(plan)


@pytest.mark.parametrize('mutation',(None,'missing','duplicate','wrong_document','nonfinite','overlap','wrong_groups','other_rank','open_hook'))
def test_original_wire_identities_all2304_waits_and_hook_bounds_are_required(monkeypatch,mutation):
    wire=compiled();stage=wire['gpus'].index(4);rows=[]
    for repetition in (0,1,2):
        for r in wire['programs'][stage]:
            if r['kind']=='compute':continue
            message=wire['messages'][r['message']];before=float(len(rows)+1)
            rows.append(dict(repetition=repetition,receive=r['kind']=='recv',message=r['message'],peer=r['peer'],
                start=r['start'],end=r['end'],phase=message['phase'],document=message['document'],
                CPU_start_monotonic_seconds=before,CPU_stop_monotonic_seconds=before+.5))
    trace=dict(CPU_annotation_windows=8,bounded_CPU_annotations=True,CUDA_continuous_for_entire_capture=True,
        native_calls_outside_CPU_windows=1,actual_apply_hook_restored=True,native_forward_unmodified=True,prepared_projection_groups=28)
    results=[{} for _ in range(6)];results[4]=dict(transport_kernel_trace=trace,host_relay_request_waits=rows)
    if mutation=='missing':rows.pop()
    if mutation=='duplicate':rows[1]=deepcopy(rows[0])
    if mutation=='wrong_document':rows[0]['document']=9
    if mutation=='nonfinite':rows[0]['CPU_stop_monotonic_seconds']=float('inf')
    if mutation=='overlap':rows[1]['CPU_start_monotonic_seconds']=rows[0]['CPU_start_monotonic_seconds']
    if mutation=='wrong_groups':trace['prepared_projection_groups']=27
    if mutation=='other_rank':results[1]['host_relay_request_waits']=[]
    if mutation=='open_hook':trace['actual_apply_hook_restored']=False
    monkeypatch.setattr(worker,'_traces',lambda *args:dict(passed=True))
    monkeypatch.setattr(worker.parent.parent.parent,'programs',lambda plan:(wire,[]))
    if mutation is None:assert worker.validate_results({},results)['all2304_GPU4_CPU_request_wait_identities_and_bounds_exact']
    else:
        with pytest.raises(AssertionError):worker.validate_results({},results)
