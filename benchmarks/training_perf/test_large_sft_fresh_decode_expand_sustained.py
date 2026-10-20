from benchmarks.training_perf import large_sft_fresh_decode_expand_sustained_run as runner
from benchmarks.training_perf import large_sft_fresh_decode_expand_sustained_readout as reader


def test_controller_keeps_original_counters_owner_checks_stopping_and_cost_admission():
    assert runner.controller.__code__ is runner.parent.controller.__code__
    assert runner.controller.__globals__=={**runner.parent.controller.__globals__,
        'validate_plan':runner.validate_plan,'ENTRY':runner.Path(runner.__file__).absolute()}
    assert runner.validate_plan.__code__ is runner.parent.validate_plan.__code__
    assert runner.validate_plan.__globals__['validate_pilot'] is runner.worker.pilot.validate_plan
    assert runner.COST==dict(worker_seconds=1220,controller_seconds=1280,host_max_ram_gib=164)
    assert runner.main.__globals__['worker'] is runner.worker and runner.main.__globals__['controller'] is runner.controller


def test_reader_keeps_all_original_continuous600_counters_energy_payload_and_diagnostics():
    assert reader.read_common600.__code__ is reader.parent.closed.__code__
    assert reader.read_common600.__globals__['runner'] is runner
    assert reader.read_common600.__globals__['read_async'] is reader.read_async
    assert reader.read_async.__globals__['read_model'] is reader.read_model
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['validate_pilot'] is reader.pilot_reader.closed_validate


def test_every_physical_stage_keeps_its_original_frozen_storage_and_live_prefetch_domains():
    stages=runner.worker.foundation.parent.worker.__globals__['schedule'].STAGES
    assert [list(row) for row in stages]==[[2,0,9],[0,9,21],[3,21,29],[1,29,41],[4,41,48],[5,48,60]]
    for rank,selected in runner.worker.pilot.SELECTED_BY_RANK.items():
        first,last=next((first,last) for card,first,last in stages if card==rank)
        assert all(first<=int(stem.split('.')[3])<last for stem in selected)
