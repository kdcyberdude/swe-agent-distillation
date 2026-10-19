from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_global47_stage as m


def test_stage_keeps_root_bytes_independent_gradients_and_quota():
    source=m.source()
    assert 'with anchors.binding(debug=True)' in source
    assert 'worker=_guarded_worker(torch,worker,plan)' in source
    assert "sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)" in source
    assert 'torch.equal(x.view(torch.int16),y.view(torch.int16))' in source
    assert "report['GPU_MLP']==[42,43,44,45,47]" in source
    assert m.resident._run.__globals__['stage'].two_documents is m.resident.operation


def test_stage_restores_global_cache_selection_after_operation_failure(monkeypatch,tmp_path):
    before=m.stage.pipeline.GPU_MLP;seen=[]
    monkeypatch.setattr(m,'validate_plan',lambda p:p)
    monkeypatch.setitem(sys.modules,'torch',SimpleNamespace())
    monkeypatch.setattr(m.cached.cache,'binding',lambda:nullcontext({}))
    monkeypatch.setattr(m.stage.memory,'Meter',lambda torch:SimpleNamespace(binding=lambda:nullcontext({})))
    def fail(*args):
        seen.append(m.stage.pipeline.GPU_MLP)
        raise RuntimeError('operation failed')
    monkeypatch.setattr(m.resident,'_run',fail)
    with pytest.raises(RuntimeError,match='operation failed'):m.run({},tmp_path)
    assert seen==[m.placement.swap(before)]
    assert m.stage.pipeline.GPU_MLP is before
