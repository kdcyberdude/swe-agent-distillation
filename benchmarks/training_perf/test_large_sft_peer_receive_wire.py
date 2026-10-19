import inspect
from threading import Barrier
import textwrap

from benchmarks.training_perf import large_sft_peer_receive_wire as worker
from benchmarks.training_perf import large_sft_peer_receive_wire_probe as probe
from benchmarks.training_perf.test_large_sft_host_relay_wire import setup


def test_only_receive_pool_selection_and_atomic_enqueue_change_request_math():
    restored=worker.receive_source()
    for before,after in reversed(worker.SEAMS):restored=restored.replace(after,before,1)
    assert restored==textwrap.dedent(inspect.getsource(worker.parent.Runtime.irecv))
    assert worker.Runtime.isend is worker.parent.Runtime.isend
    assert worker.Runtime.message is worker.parent.Runtime.message
    assert worker.Runtime.irecv.__globals__['Request'] is worker.parent.Request


def test_original_single_peer_two_pass_bits_tags_and_retirement_still_pass(monkeypatch):
    old,_,submitted=setup(monkeypatch)
    runtime=worker.Runtime(old.torch,old.real_dist,old.compiled,0)
    for _ in range(2):result=runtime.execute(lambda row,incoming:incoming.clone())
    assert result['passes']==2 and result['sends']==result['receives']==4
    assert result['peer_receive_progress']==dict(policy=worker.POLICY,peers=[0],all_workers_closed=True,atomic_shared_H2D_enqueue=True)
    assert runtime.send_pool is runtime.recv_pool is None and not runtime.recv_pools
    assert [tag for receive,tag,size in submitted if receive]==[0,2,4,6]


def test_distinct_peers_can_both_wait_without_holding_submission_lock(monkeypatch):
    runtime,_,_=setup(monkeypatch)
    # CPU-only fixture: prepost two independent peers into distinct slots.
    program=runtime.program;second=program.pop(3);program.insert(1,second)
    second.update(slot=1,peer_stage=5,peer=5)
    runtime.compiled['messages'][2]['source']=5
    next(r for r in program if r['kind']=='compute' and r['document']==1)['input_slot']=1
    runtime.compiled['input_slots'][0]=2
    runtime=worker.Runtime(runtime.torch,runtime.real_dist,runtime.compiled,0)
    barrier=Barrier(2);original=runtime.real_dist.irecv
    def receive(*args,**kwargs):
        request=original(*args,**kwargs);wait=request.wait
        def both_ready():barrier.wait(timeout=2);return wait()
        request.wait=both_ready
        return request
    runtime.real_dist.irecv=receive
    result=runtime.execute(lambda row,incoming:incoming.clone())
    assert result['peer_receive_progress']['peers']==[0,5]
    assert result['receives']==2 and not runtime.recv_pools


def test_canary_keeps_all_original_packet_delay_allocator_and_resource_guards():
    assert probe.run.__code__ is probe.parent.run.__code__
    assert probe.run.__globals__['transport'].Runtime is worker.Runtime
    assert probe.run.__globals__['validate_plan'] is probe.parent.parent.validate_plan
    assert probe.run.__globals__['_canary'] is probe.parent.canary
