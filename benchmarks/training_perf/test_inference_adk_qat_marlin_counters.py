import csv
import io

import pytest

from inference_adk_qat_marlin_counters import metrics, parse_raw


def fixture_csv(**changes):
    names = metrics(0)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=['ID', 'Kernel Name', 'profiler__replayer_passes', *names])
    writer.writeheader()
    writer.writerow({key: ('ns' if key == names[0] else 'byte' if 'bytes' in key else '%') for key in names})
    row = {'ID': '0', 'Kernel Name': 'projection.M640/void marlin::Marlin<int, bool>()', 'profiler__replayer_passes': '3',
           **{key: '10' for key in names}}
    row.update(changes)
    writer.writerow(row)
    return stream.getvalue()


def test_counter_names_match_installed_blackwell_and_ada_queries():
    assert 'dram__bytes_op_read.sum' in metrics(0)
    assert 'dram__bytes_read.sum' in metrics(2)
    assert any('tensor_cycles_active_v2.' in key for key in metrics(2))
    with pytest.raises(ValueError):
        metrics(6)


def test_csv_retains_multiple_replay_passes_without_treating_them_as_wall_time():
    result = parse_raw(fixture_csv(), metrics(0), {'projection.M640'})
    assert result['projection.M640'][0]['replay_passes'] == 3
    assert result['projection.M640'][0]['metrics']['gpu__time_duration.sum'] == 10


def test_explicit_attention_prefixes_preserve_the_default_native_marlin_guard():
    data = fixture_csv(**{'Kernel Name': 'projection.M640/kernel_unified_attention_compiled'})
    with pytest.raises(ValueError):
        parse_raw(data, metrics(0), {'projection.M640'})
    assert parse_raw(data, metrics(0), {'projection.M640'}, ('kernel_unified_attention',))
    with pytest.raises(ValueError):
        parse_raw(data, metrics(0), {'projection.M640'}, ('reduce_segments',))


@pytest.mark.parametrize('changes,ranges', [
    ({'gpu__time_duration.sum': '0'}, {'projection.M640'}),
    ({'dram__bytes_op_read.sum': 'nan'}, {'projection.M640'}),
    ({'dram__bytes_op_write.sum': '-1'}, {'projection.M640'}),
    ({'profiler__replayer_passes': '0'}, {'projection.M640'}),
    ({'Kernel Name': 'undeclared'}, {'projection.M640'}),
    ({'Kernel Name': 'projection.M640/unrelated_kernel'}, {'projection.M640'}),
    ({}, {'projection.M640', 'projection.M8192'}),
])
def test_rejects_invalid_or_unattributed_counters(changes, ranges):
    with pytest.raises(ValueError):
        parse_raw(fixture_csv(**changes), metrics(0), ranges)
