"""Global library preference must be restored, including on a failed GEMM."""
from types import SimpleNamespace

import pytest

import large_sft_native_lt_rows_probe as probe


@pytest.mark.parametrize('fail',[False,True])
def test_library_preference_restored(fail):
    state = ['original']
    def preferred(value=None):
        if value is not None:state[0] = value
        return state[0]
    torch = SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(
        preferred_blas_library=preferred,
        matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))))
    class Left:
        def __matmul__(self,other):
            assert state[0] == 'cublaslt'
            if fail:raise RuntimeError('injected GEMM failure')
            return other
    if fail:
        with pytest.raises(RuntimeError,match='injected GEMM failure'):
            probe.matmul(torch,Left(),42)
    else:assert probe.matmul(torch,Left(),42) == 42
    assert state[0] == 'original'


def test_actual_source_compiles_with_all_six_seams():
    compile(probe.source(),'<lt-row-probe>','exec')
