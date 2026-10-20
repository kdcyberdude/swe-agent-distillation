from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU0_Marlin_forward_probe as worker


def cases():
    metric=dict(finite=True,relative_L2=.001,max_representation_excess_over_RMS=.001,significant_outlier_count=0)
    return [dict(name=name,rows=m,native_public_ABI_all_words_exact=True,
        checks={str(mode):dict(metric) for mode in worker.MODES},semantic={str(mode):True for mode in worker.MODES},
        timing={str(mode):dict(seconds=[.003 if mode==0 else .002]*5,median_seconds=.003 if mode==0 else .002) for mode in worker.MODES})
        for name in ('gate_up','down') for m in worker.ROWS]


def test_shortlist_requires_fixed_numerics_and_conservative_tail_costs():
    rows=cases();result=worker.summarize(rows);assert result['passed'] and not result['model_integration_admitted']
    rows[0]['checks']['1']['significant_outlier_count']=1
    for row in rows:
        if row['rows']!=1024:row['timing']['2']=dict(seconds=[.1]*5,median_seconds=.1)
    result=worker.summarize(rows);assert not result['passed']
    assert not result['modes'][0]['all_proxy_FP64_zero_basis_and_tails_passed']
    assert result['modes'][1]['conditional_gain_after_tail_penalty']<0


def test_missing_tail_or_nonfinite_timing_cannot_shortlist():
    rows=cases()
    with pytest.raises(AssertionError):worker.summarize(rows[:-1])
    rows[0]['timing']['0']['seconds'][0]=float('nan')
    with pytest.raises(AssertionError):worker.summarize(rows)


def test_E2B_geometry_and_non_CUDA_input_rejected_before_native_launch():
    adapter=worker.launch.Adapter.__new__(worker.launch.Adapter)
    for m,n,k in ((128,24576,1536),(1024,21504,5376),(1024,43008,5376)):
        with pytest.raises(AssertionError):adapter.run(SimpleNamespace(),SimpleNamespace(shape=(m,k),is_cuda=False),
            None,None,None,SimpleNamespace(shape=(m,n)),None,170,1)
