import pytest

import inference_adk_e2b_eager_canary_v2 as canary
from inference_e2b_native_identity import lineage
from gpu_queue import UUIDS


def evidence():
    reports=[];owners=[]
    for rank,physical in enumerate([5,4,3,2,1,0]):
        pid=100+rank;parent=20+rank
        reports.append(dict(uuid=UUIDS[physical],pid=pid,lineage=[dict(pid=pid,parent_pid=parent,title='VLLM::Worker'),
            dict(pid=parent,parent_pid=0,title=f'VLLM::EngineCore_DP{rank}')],
            worker_class='Worker',worker_module='vllm.v1.worker.gpu_worker',tensor_parallel=1,pipeline_parallel=1,
            data_parallel=1,data_parallel_rank=0,dtype='torch.bfloat16',quantization=None,context_length=32768,
            seed=42,enforce_eager=True,cache_dtype='auto',prefix_caching=False,fast_prefill=False))
        owners.append(dict(uuid=UUIDS[physical],pid=1000+rank,name='VLLM::Worker',namespace_pids=[1000+rank,pid],cgroup_sha256='container'))
    return reports,owners


@pytest.mark.parametrize('fault',[None,'missing','duplicate_rank','wrong_uuid','wrong_pid','no_engine','broken_parent','precision','seed','unrelated_owner'])
def test_identity_requires_actual_rank_uuid_pid_and_native_policy(fault):
    reports,owners=evidence()
    if fault=='missing':reports.pop()
    if fault=='duplicate_rank':reports[-1]['lineage'][1]['title']='VLLM::EngineCore_DP0'
    if fault=='wrong_uuid':reports[0]['uuid']=UUIDS[0]
    if fault=='wrong_pid':owners[0]['namespace_pids'][-1]=999
    if fault=='no_engine':reports[0]['lineage'][1]['title']='python3'
    if fault=='broken_parent':reports[0]['lineage'][0]['parent_pid']=999
    if fault=='precision':reports[0]['dtype']='torch.float16'
    if fault=='seed':reports[0]['seed']=0
    if fault=='unrelated_owner':owners.append(dict(owners[0],pid=10000,cgroup_sha256='unrelated'))
    if fault:
        with pytest.raises(ValueError):canary.validated_workers(reports,owners,UUIDS)
    else:
        # EngineCore CUDA contexts may coexist with model workers in this container.
        owners.append(dict(owners[0],pid=10000,namespace_pids=[10000,20],name='VLLM::EngineCore_DP0'))
        rows=canary.validated_workers(reports,owners,UUIDS)
        assert [r['uuid'] for r in rows]==list(reversed(UUIDS))


def test_actual_mapping_drives_unchanged_canary_original_physical_routing(tmp_path,monkeypatch):
    reports,owners=evidence();rows=canary.validated_workers(reports,owners,UUIDS)
    monkeypatch.setattr(canary,'identify',lambda *a:rows)
    calls=[];configured=[UUIDS[i] for i in [2,3,4,0,1,5]]
    def leaf(*a,**kw):
        uuids=kw['spec']['serving_gpu_uuids'];calls.append(uuids)
        for index in canary.original.INDICES:
            rank=uuids.index(UUIDS[index%6]);assert rows[rank]['uuid']==UUIDS[index%6]
        return {'short_gate_passed':True}
    monkeypatch.setattr(canary,'CANARY',leaf)
    spec=dict(serving_gpu_uuids=configured)
    assert canary.screen([],{},tmp_path,None,clock=lambda:0,spec=spec,context=None)['short_gate_passed']
    assert spec['serving_gpu_uuids']==configured and calls==[list(reversed(UUIDS))]


def test_lineage_reads_process_parent_chain(tmp_path):
    for pid,parent,title in [(100,20,'VLLM::Worker'),(20,1,'VLLM::EngineCore_DP4'),(1,0,'api')]:
        folder=tmp_path/str(pid);folder.mkdir();(folder/'status').write_text(f'PPid:\t{parent}\n')
        (folder/'cmdline').write_bytes(title.encode()+b'\0unused')
    assert [r['title'] for r in lineage(100,tmp_path)]==['VLLM::Worker','VLLM::EngineCore_DP4','api']
