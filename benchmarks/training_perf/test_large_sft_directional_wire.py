from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_directional_wire as m

GPUS=[2,0,3,1,4,5]


def fixture(stage):
    events=[];world=object()
    def options():return SimpleNamespace(config=SimpleNamespace(min_ctas=None,max_ctas=None))
    def group(**kwargs):
        assert kwargs['ranks']==list(range(6)) and kwargs['backend']=='nccl' and kwargs['timeout'].total_seconds()==90
        assert kwargs['pg_options'].config.min_ctas==kwargs['pg_options'].config.max_ctas==1
        phase=kwargs['group_desc'].split('_')[-3];result=object();events.append(('create',phase,result));return result
    dist=SimpleNamespace(group=SimpleNamespace(WORLD=world),get_rank=lambda:GPUS[stage],get_world_size=lambda:6,
        ProcessGroupNCCL=SimpleNamespace(Options=options),new_group=group,
        isend=lambda value,**kwargs:events.append(('send',value,kwargs)),
        irecv=lambda value,**kwargs:events.append(('recv',value,kwargs)),
        destroy_process_group=lambda group:events.append(('destroy',group)))
    return dist,events


@pytest.mark.parametrize('stage',range(6))
def test_each_physical_neighbor_and_direction_uses_only_its_wire_group(stage):
    dist,events=fixture(stage);directions=m.Directions(dist,GPUS,stage);value=object()
    assert [event[1] for event in events]==['F','B']
    for peer_stage in (stage-1,stage+1):
        if peer_stage not in range(6):continue
        peer=GPUS[peer_stage]
        directions.isend(value,dst=peer);directions.irecv(value,src=peer)
        send_phase='F' if peer_stage>stage else 'B';recv_phase='B' if peer_stage>stage else 'F'
        assert events[-2]==('send',value,dict(dst=peer,group=directions.groups[send_phase]))
        assert events[-1]==('recv',value,dict(src=peer,group=directions.groups[recv_phase]))
    world=dist.group.WORLD;directions.close()
    assert events[-2:]==[('destroy',directions.groups['B']),('destroy',directions.groups['F'])]
    assert dist.group.WORLD is world and directions.proof['wire_groups_closed']


def test_foreign_peer_phase_global_override_or_closed_group_is_rejected(monkeypatch):
    dist,events=fixture(2);directions=m.Directions(dist,GPUS,2)
    for peer in (GPUS[2],GPUS[5],999):
        with pytest.raises(AssertionError):directions.isend(None,dst=peer)
    runtime=m.Runtime.__new__(m.Runtime);runtime.stage=2;runtime.dist=directions
    runtime.compiled=dict(gpus=GPUS,messages=[dict(source=2,destination=3,start=0,end=2,phase='B')])
    row=dict(message=0,peer_stage=3,peer=GPUS[3],start=0,end=2)
    with pytest.raises(AssertionError,match='Wire phase'):runtime.message(row,'send')
    directions.close()
    with pytest.raises(AssertionError):directions.irecv(None,src=GPUS[1])
    monkeypatch.setenv('NCCL_MAX_CTAS','4')
    with pytest.raises(AssertionError,match='Global channel'):m.Directions(dist,GPUS,2)


def test_original_buffer_executor_is_inherited_and_physical_sync_precedes_group_cleanup():
    assert m.Runtime.execute is m.parent.Runtime.execute
    runtime=m.Runtime.__new__(m.Runtime);events=[]
    runtime.passes=1;runtime.inputs={};runtime.ready_outputs={};runtime.pending_sends={}
    runtime.device='cuda3';runtime.torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda device:events.append(('sync',device))))
    runtime.dist=SimpleNamespace(close=lambda:events.append(('close',)),proof=dict(wire_groups_closed=True))
    assert runtime.close()==dict(wire_groups_closed=True) and events==[('sync','cuda3'),('close',)]
    runtime.pending_sends[0]=object()
    with pytest.raises(AssertionError):runtime.close()
