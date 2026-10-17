import copy
import inspect

import pytest

from benchmarks.training_perf import large_sft_cached_setup_readout as candidate


def test_counter_audit_accepts_used_and_unvisited_sources_without_changing_other_checks():
    proof=dict(modules=[dict(hits=7,misses=1,entries=1,max_entries=1),dict(hits=0,misses=0,entries=0,max_entries=1)],
        compiled_code=dict(hits=31,misses=17,entries=17,max_entries=128))
    candidate.check_source_modules(proof)
    for changes in [dict(misses=1),dict(hits=1),dict(max_entries=2)]:
        bad=copy.deepcopy(proof);bad['modules'][1].update(changes)
        with pytest.raises(AssertionError):candidate.check_source_modules(bad)
    bad=copy.deepcopy(proof);bad['compiled_code']['max_entries']=129
    with pytest.raises(AssertionError):candidate.check_source_modules(bad)
    before="        assert all(row['misses']==row['entries']==row['max_entries']==1 for row in proof['modules'])"
    assert candidate.source().replace('        _check_source_modules(proof)',before,1)==inspect.getsource(candidate.parent.readout)
