import inspect
from benchmarks.training_perf import large_sft_global_setup_cache as cache
from benchmarks.training_perf import large_sft_recomputed_KV_frame as helper
from benchmarks.training_perf import large_sft_twohelper_cached_probe as probe
from benchmarks.training_perf.test_large_sft_global_setup_cache import provider_fixture


def test_existing_model_cache_keeps_helper_code_identical_and_every_report_namespace_fresh(monkeypatch):
    import torch
    original=helper.bind
    provider_fixture(monkeypatch,torch)
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *args:(12,0))
    device=torch.device('cuda',2)
    control=original(torch,32140,device,41)
    with cache.binding() as proof:
        bounds=[original(torch,total,device,index) for total,index in ((32140,41),(32212,47),(32140,41),(32212,47))]
        reports=[]
        for bound in bounds:
            assert helper.code_identity(bound.operation.__code__)==helper.code_identity(control.operation.__code__)
            assert bound.operation.__globals__ is not control.operation.__globals__
            report=inspect.getclosurevars(bound.operation.__globals__['_statistics']).nonlocals['report']
            assert report is bound.report and report['recomputed_queries']==0
            assert all(report is not other for other in reports)
            reports.append(report)
        reports[0]['recomputed_queries']=1
        assert all(report['recomputed_queries']==0 for report in reports[1:])
    assert proof['closed'] and proof['compiled_code']['hits']>0 and not torch.cuda.is_initialized()
    assert probe._main.__globals__['rank_main'] is probe.rank_main
