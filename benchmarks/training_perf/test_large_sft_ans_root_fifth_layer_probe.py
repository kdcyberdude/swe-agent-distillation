from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_ans_root_fifth_layer_probe as worker
from benchmarks.training_perf import large_sft_ans_root_fifth_layer_readout as audit


@pytest.mark.parametrize('raises',[False,True])
def test_only_stage_layer24_is_added_and_selection_restores_on_failure(raises):
    original=(6,25,26,27,28,58)
    pipeline=SimpleNamespace(GPU_MLP=original)
    stub=SimpleNamespace(parent=SimpleNamespace(pipeline=pipeline))
    def exercise():
        with worker.selection(stub):
            assert pipeline.GPU_MLP==(6,24,25,26,27,28,58)
            if raises:raise RuntimeError('failed stage')
    if raises:
        with pytest.raises(RuntimeError):exercise()
    else:exercise()
    assert pipeline.GPU_MLP is original


def test_fifth_layer_keeps_native_gradient_checks_and_exact_host_accounting():
    source=worker.source()
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert "previous['GPU_MLP']==[25,26,27,28] and report['GPU_MLP']==[24,25,26,27,28]" in source
    changed=audit.source()
    assert 'gate=total*4*21504*2' in changed
    assert "host_bytes+saved+plan['mixed_case']['host_slots']*1024*48384*2" in changed
