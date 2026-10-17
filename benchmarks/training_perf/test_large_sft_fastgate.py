from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from types import SimpleNamespace
import uuid
import pytest
from benchmarks.training_perf import large_sft_fastgate as candidate
from benchmarks.training_perf import large_sft_group2_fastgate_run as worker


class Store:
    def __init__(self):self.values={};self.lock=Lock()
    def compare_set(self,key,old,new):
        with self.lock:
            value=self.values.get(key,b'')
            if value==old:self.values[key]=new
            return self.values[key]
    def check(self,keys):
        with self.lock:return all(key in self.values for key in keys)
    def get(self,key):
        with self.lock:return self.values[key]


@pytest.mark.parametrize('mismatch',[False,True])
def test_short_poll_preserves_all_six_nonce_claims_and_common_abort(mismatch):
    base=worker.parent.parent.base
    module=base.load(base.RESEARCH/'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','fastgate_test')
    module=candidate.bind(module);store=Store();attempt=uuid.uuid4().hex
    gates=[module.CohortGate(store,rank,attempt,timeout=1) for rank in range(6)]
    def run(rank):
        try:
            for step in range(4):gates[rank](['ready',step+int(mismatch and rank==5)])
            return True
        except RuntimeError:return False
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(run,range(6)))
    assert results==[not mismatch]*6
    if not mismatch:
        assert [g.serial for g in gates]==[4]*6 and len(store.values)==24
        assert all('nonce' in value.decode() for value in store.values.values())
    else:assert any(key.endswith('/abort') for key in store.values)


def test_short_poll_worker_factory_preserves_native_source_inverse(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    f=worker.make_run(dict(norm_native_reductions=False,saved_decoders_per_group={str(i):2 for i in range(6)}),SimpleNamespace(),object())
    assert f.sft600_source_inverse_verified
