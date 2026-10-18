import pytest
import json
from benchmarks.training_perf import large_sft_root_anchor_copy_stream_cache as m
from benchmarks.training_perf.large_sft_root_anchor_copy_stream_readout import readout


def test_side_allocator_is_selected_only_inside_scope_and_nested_changes_restore():
    base=m.parent.parent.parent;original=base.Roots.read_host
    with m.binding() as proof:
        assert base.Roots.read_host is original and proof['H2D_allocation_stream']=='copy'
        assert proof['root_anchor_finish_dispatch']=='active_layer_cache'
    assert base.Roots.read_host is original and not base.BOUND and proof['restored']


def test_side_allocator_restores_even_when_stage_raises():
    base=m.parent.parent.parent;original=base.Roots.read_host;stage_finish=base.mixed.Stage.finish
    with pytest.raises(RuntimeError):
        with m.binding():raise RuntimeError('restore')
    assert base.Roots.read_host is original and base.mixed.Stage.finish is stage_finish and not base.BOUND


def test_side_allocator_still_requires_successful_complete_stage(tmp_path):
    (tmp_path/'receipt.json').write_text(json.dumps(dict(exit_code=1,timed_out=False)))
    with pytest.raises(AssertionError,match='Closed successful'):readout(tmp_path)
