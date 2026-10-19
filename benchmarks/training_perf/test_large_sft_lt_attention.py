from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_lt_attention as candidate


@pytest.mark.parametrize('fail',[False,True])
def test_backend_change_is_confined_to_vjp_and_restored_after_exceptions(monkeypatch,fail):
    state=dict(backend='cublas')
    def select(value=None):
        if value is not None:state['backend']=value
        return state['backend']
    def vjp(*args):
        assert state['backend']=='cublaslt'
        if fail:raise ValueError('native failure')
        return args
    forward=object()
    monkeypatch.setattr(candidate.parent,'create',lambda *a,**k:SimpleNamespace(vjp=vjp,forward=forward))
    torch=SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(preferred_blas_library=select)))
    core=candidate.create(torch,enabled=True)
    assert core.forward is forward and state['backend']=='cublas'
    if fail:
        with pytest.raises(ValueError,match='native failure'):core.vjp('q','k','v','g',None)
    else:
        assert core.vjp('q','k','v','g',None)==('q','k','v','g',None)
    assert state['backend']=='cublas'
