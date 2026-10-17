from types import SimpleNamespace

from benchmarks.training_perf import large_sft_expandable31_KV_pipeline as candidate


def test_real_worker_only_adds_storage_witness_and_failure_snapshot():
    original=candidate.parent.parent.worker_source();changed=candidate.source()
    for before,after,count in reversed(candidate.SEAMS):
        assert changed.count(after)==count
        changed=changed.replace(after,before,count)
    assert changed==original
    assert candidate.rank_main.__globals__['layers'].Stage is candidate.parent.Stage
    assert candidate.rank_main.__globals__['schedule'].GPU_MLP==candidate.parent.GPU_MLP
    assert candidate.main.__globals__['validate_plan'] is candidate.validate_plan
    assert candidate.main.__globals__['rank_main'] is candidate.rank_main


def test_witness_checks_actual_buffer_storage_and_preserves_pointer(monkeypatch):
    calls=[];value=object();config=candidate.canary.CONFIG
    monkeypatch.setenv('PYTORCH_ALLOC_CONF',config)
    monkeypatch.setattr(candidate.canary,'expandable_storage',lambda torch,tensor:
        (calls.append(tensor) or True))
    torch=SimpleNamespace(version=SimpleNamespace(git_version='installed'),
        cuda=SimpleNamespace(nccl=SimpleNamespace(version=lambda:(2,29,7))))
    report={};plan=dict(allocator_configuration=config,expandable_allocator_torch_commit='installed')
    candidate.record_allocator(dict(torch=torch,rank=2,send=value,plan=plan,report=report))
    assert calls==[value] and report['expandable_allocator']['routing_buffer_storage_is_expandable']
    assert report['expandable_allocator']['rank']==2
