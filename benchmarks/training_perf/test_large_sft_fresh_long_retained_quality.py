import inspect
import pytest
from benchmarks.training_perf import large_sft_fresh_long_retained_quality as runner
from benchmarks.training_perf import large_sft_fresh_long_retained_quality_readout as reader


def test_every_original_scorer_restore_and_closed_evaluation_check_is_preserved():
    assert runner.validator_source().replace(runner.AFTER,runner.BEFORE,1)==inspect.getsource(runner.parent.validate_plan)
    assert runner.rank_main is runner.parent.rank_main
    assert runner.main.__globals__['rank_main'] is runner.parent.rank_main
    changed=reader.source()
    for before,after in reversed(reader.SEAMS):changed=changed.replace(after,before,1)
    assert changed==inspect.getsource(reader.parent.closed)
    assert reader.closed.__globals__['native_reader'].closed is reader.native.closed
    assert reader.closed.__globals__['pilot_reader'] is reader.pilot_reader
    assert reader.closed.__globals__['__file__']==reader.__file__


@pytest.mark.parametrize('seed',[7,11])
def test_quality_pair_requires_same_actual_step_not_the_twenty_step_cap(seed,monkeypatch):
    scorer=str(reader.base.HERE/'large_sft_quality.py')
    common=dict(checkpoint_identity={'header':'same'},operation={'targets':2027},GPU_UUIDs=list(range(6)),
        expected_checkpoint_layer_scalar_sha256='scalars',inputs='inputs',source_sha256={'inputs':'tokens',scorer:'scorer'})
    fixture={'path':'fixture','sha256':'mask'}
    plan={**common,'evaluation_seed':seed,'quality_fixture':fixture,'retained_state':dict(completed_measured_updates=12)}
    native={**common,'seed':seed,'updates':12,'quality_fixture':fixture}
    pilot={**common,'seed':seed,'updates':20,'mode':'sustained','stopping_policy':'first_all6_common600_after_warmup_max20_updates'}
    score=dict(nll=2.,per_repo={'repo':2.});control=dict(passed=True,closed_original_native_control_complete=True,seed=seed,updates=12,
        initial_adapter_sha256='initial',score=score)
    candidate=dict(plan=plan,native_plan=native,pilot_plan=pilot,pilot_completed_updates=12,pilot_initial_adapter_sha256='initial',score=score)
    monkeypatch.setattr(reader.quality,'paired_bootstrap',lambda a,b:dict(passed=True))
    result=reader.compare(control,candidate);assert result['longer_heldout_endpoint_passed'] and not result['multiple_seed_quality_qualified']
    with pytest.raises(AssertionError):reader.compare(control,{**candidate,'pilot_completed_updates':13})
    with pytest.raises(AssertionError):reader.compare({**control,'seed':18-seed},candidate)
