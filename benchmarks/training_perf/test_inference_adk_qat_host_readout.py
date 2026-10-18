from copy import deepcopy
import pytest

from inference_adk_qat_host_readout import summarize


def fixture():
    rows = []
    for i in range(2):
        rows.append(dict(monotonic_ns=(10 + i * 2) * 10**9,
            cpu_stat=f'usage_usec {i * 8000000}\nnr_throttled 0\n',
            serving_processes=[dict(pid=17, comm='VLLM::Worker', start_ticks=1,
                user_ticks=i * 150, system_ticks=i * 50, state='D' if i else 'R')],
            CPU_ticks_per_second=100, host_process_CPU_ns=i * 500000000,
            io_pressure=f'some avg10=0.00 total={i * 1000000}\nfull avg10=0.00 total=0\n',
            memory_pressure='some avg10=0.00 total=0\nfull avg10=0.00 total=0\n',
            memory_current=3 * 2**30))
    return rows, [dict(pid=17, comm='VLLM::Worker', start_ticks=1)]


def test_serving_threads_count_once_and_other_CPU_is_a_residual():
    rows, original = fixture()
    result = summarize(rows, original)
    assert result['cgroup_average_cores'] == 4
    assert result['original_serving_average_cores'] == 1
    assert result['actor_tool_and_other_residual_cores'] == 3
    assert result['controller_average_cores'] == .25
    assert result['pressure_wall_percent']['io_pressure'] == dict(some=50, full=0)
    assert result['per_process'][0]['sampled_states'] == dict(R=1, D=1)


@pytest.mark.parametrize('failure', ['missing', 'identity', 'counter', 'collector_error'])
def test_incomplete_identity_or_reversed_counters_never_become_zero_CPU(failure):
    rows, original = fixture()
    if failure == 'missing':
        rows[-1]['serving_processes'] = []
    elif failure == 'identity':
        rows[-1]['serving_processes'][0]['start_ticks'] += 1
    elif failure == 'counter':
        rows[-1]['serving_processes'][0]['user_ticks'] = -100
    else:
        rows[-1]['serving_processes'] = [dict(pid=17, error='outside_owned_cgroup')]
    result = summarize(rows, original)
    assert not result['complete_serving_coverage']
    assert result['original_serving_average_cores'] is None
    assert result['actor_tool_and_other_residual_cores'] is None


def test_invalid_host_clock_and_CPU_frequency_fail():
    rows, original = fixture()
    broken = deepcopy(rows)
    broken[-1]['monotonic_ns'] = broken[0]['monotonic_ns']
    with pytest.raises(ValueError, match='clocks'):
        summarize(broken, original)
    broken = deepcopy(rows)
    broken[-1]['CPU_ticks_per_second'] = 50
    with pytest.raises(ValueError, match='frequency'):
        summarize(broken, original)
