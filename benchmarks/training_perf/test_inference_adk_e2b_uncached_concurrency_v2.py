import io

import pytest

import inference_adk_e2b_uncached_concurrency_v2 as control


def test_raw_preemption_counter_is_required_and_increments_reject_screen(tmp_path,monkeypatch):
    for label,after,passed in [('stable','vllm:num_preemptions_total{model_name="E2B"} 0\n',True),
                              ('increment','vllm:num_preemptions_total{model_name="E2B"} 1\n',False),
                              ('missing','vllm:other 0\n',False)]:
        folder=tmp_path/label;folder.mkdir();raw=iter(['vllm:num_preemptions_total{model_name="E2B"} 0\n',after])
        monkeypatch.setattr(control,'urlopen',lambda *a,**kw:io.BytesIO(next(raw).encode()))
        action=lambda:control.measured_screen(lambda *a,**kw:'unchanged comparator',None,dict(port=1),folder,None)
        if passed:assert action()=='unchanged comparator'
        else:
            with pytest.raises(ValueError):action()
        assert (folder/'preemption_before.metrics.json').exists()
