import pytest
import json
from pathlib import Path

from benchmarks.training_perf import large_sft_optimized_readout as readout
from benchmarks.training_perf.test_large_sft_milestone_readout import report, UUIDS


@pytest.mark.parametrize('mfu,expected', [(19.999,False),(20.,False),(20.001,True),(22.,True)])
def test_strict_average20_preserves_all_ten_windows(mfu, expected):
    value = report()
    value['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct'] = mfu
    passed, error = readout.measured20(value, UUIDS)
    assert passed is expected and error is None
    assert len(value['sustained_MFU']['windows']) == 10


@pytest.mark.parametrize('mutate', [
    lambda r:r['counters'][2]['windows'][10].update(full_window_counter_coverage=False),
    lambda r:r['energy600']['per_GPU'][5].update(boundary_brackets_complete=False),
])
def test_average22_cannot_pass_incomplete_measurements(mutate):
    value = report()
    value['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct'] = 22.
    mutate(value)
    passed, error = readout.measured20(value, UUIDS)
    assert not passed and error


@pytest.mark.parametrize('symlink_policy', [False,True])
def test_prelaunch_policy_and_source_archive_join(tmp_path, monkeypatch, symlink_policy):
    reader = readout.milestone.reader
    policy = tmp_path/'policy.json'
    policy.write_text(json.dumps(dict(declared_before_sustained_candidate_run=True,
        continuous_postwarmup_seconds=600, average_useful_MFU_lower_bound_strictly_greater_than_pct=20,
        all_ten_one_minute_windows_reported=True, individual_minute_target_required=False)))
    if symlink_policy:
        stored = tmp_path/'disk-policy.json'
        policy.rename(stored)
        policy.symlink_to(stored)
    plan = tmp_path/'plan.json'
    plan.write_text(json.dumps(dict(measurement_policy20=dict(path=str(policy), sha256=reader.sha(policy)))))
    sources = tmp_path/'sources'
    sources.mkdir()
    pins = {}
    for path in [policy,plan,Path(readout.__file__),Path(reader.__file__),Path(readout.milestone.__file__)]:
        digest = reader.sha(path)
        pins[str(path.absolute())] = digest
        (sources/digest).write_bytes(path.read_bytes())
    (tmp_path/'job.json').write_text(json.dumps(dict(source_sha256=pins)))
    (tmp_path/'launch.json').write_text(json.dumps(dict(command=['python','worker','--plan',str(plan)],uuids=UUIDS)))
    value = report()
    value['sustained_MFU']['whole']['full_six_hardware']['MFU_lower_pct'] = 22.
    monkeypatch.setattr(reader, 'analyze', lambda job:value)
    assert readout.analyze(tmp_path)['sustained_average20_measured']
