import inspect
from benchmarks.training_perf import large_sft_fresh_native_long_quality_run as runner
from benchmarks.training_perf import large_sft_fresh_native_long_quality_readout as reader


def test_long_native_entry_preserves_all_original_training_math_seed_initializer_and_collectors():
    changed=runner.validator_source()
    for before,after in reversed(runner.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(runner.parent.validate_plan)
    assert runner.worker is runner.parent.worker
    assert runner.worker.worker.__code__ is runner.parent.worker.worker.__code__
    assert runner.controller.__code__ is runner.parent.controller.__code__
    assert runner.controller.__globals__['validate_plan'] is runner.validate_plan
    assert runner.controller.__globals__['ENTRY'].name=='large_sft_fresh_native_long_quality_run.py'
    assert runner.main.__globals__['controller'] is runner.controller
    assert runner.main.__globals__['worker'] is runner.worker
    assert "proof['seed']==plan['seed'] and proof['updates']==plan['updates']" in runner.validator_source()


def test_long_native_reader_preserves_each_original_quality_source_seed_step_and_scalar_check():
    changed=reader.source()
    for before,after in reversed(reader.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(reader.parent.closed)
    assert reader.closed.__globals__['runner'] is runner
    assert reader.closed.__globals__['payload'] is reader.parent.payload
    assert reader.closed.__globals__['quality'] is reader.parent.quality
    assert reader.closed.__globals__['__file__']==reader.__file__
    assert 'range(1,updates+1)' in reader.source()
