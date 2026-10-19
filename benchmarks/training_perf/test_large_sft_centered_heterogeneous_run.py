from types import SimpleNamespace

from benchmarks.training_perf import large_sft_centered_heterogeneous_run as worker


def test_provider_preserves_global_forward_vjp_metadata_and_outer_cleanup(tmp_path,monkeypatch):
    calls = []
    derivative = object()
    def original_create(*args,**kw):
        return SimpleNamespace(forward=lambda *args:'native',vjp=derivative,
            close=lambda **kw:calls.append(kw.get('failed',False)),candidate_arithmetic='native')
    monkeypatch.setattr(worker.parent.attention,'factory',lambda plan:SimpleNamespace(create=original_create,LENGTHS=(13,)))
    monkeypatch.setattr(worker.local,'create',lambda *a,**kw:SimpleNamespace(
        forward=lambda *args:'centered',ledger={'local_forward':1}))
    monkeypatch.setenv('LARGE_SFT_HETEROGENEOUS_OUTPUT',str(tmp_path))
    monkeypatch.setenv('LOCAL_RANK','2')
    provider = worker.factory({});core = provider.create(None,enabled=True)
    assert provider.LENGTHS == (13,) and core.vjp is derivative
    assert core.forward(None,None,None,1024) == 'centered'
    assert core.forward(None,None,None,None) == 'native'
    core.close();assert calls == [False]


def test_full_worker_source_inverse_includes_unchanged_first_gradient_gate(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    run = worker.make_run(dict(norm_native_reductions=False,capture_actual_linear_VJP=True,
        saved_decoders_per_group={str(i):1 for i in range(6)}),SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified
