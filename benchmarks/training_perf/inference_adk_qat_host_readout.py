"""Attribute observed campaign CPU time without summing overlapping process RSS."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def pairs(text):
    return {key: int(value) for key, value in (line.split() for line in text.splitlines())}


def summarize(rows, expected):
    if len(rows) < 2:
        raise ValueError('Need two host observations')
    first, last = rows[0], rows[-1]
    seconds = (last['monotonic_ns'] - first['monotonic_ns']) / 1e9
    if seconds <= 0 or any(b['monotonic_ns'] <= a['monotonic_ns'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Host clocks must increase')
    cpu_first, cpu_last = pairs(first['cpu_stat']), pairs(last['cpu_stat'])
    if cpu_last['usage_usec'] < cpu_first['usage_usec']:
        raise ValueError('Cgroup CPU counter reversed')
    expected = {r['pid']: r for r in expected}
    per_process, roles = [], defaultdict(float)
    complete = True
    for pid, original in expected.items():
        samples, failures = [], Counter()
        for row in rows:
            matches = [r for r in row.get('serving_processes', []) if r['pid'] == pid]
            if len(matches) != 1:
                failures['missing_or_duplicate_PID'] += 1
                continue
            sample = matches[0]
            if 'error' in sample:
                failures[sample['error']] += 1
            elif sample['start_ticks'] != original['start_ticks'] or sample['comm'] != original['comm']:
                failures['identity_changed'] += 1
            else:
                samples.append(sample)
        valid = not failures and len(samples) == len(rows)
        ticks = [r['user_ticks'] + r['system_ticks'] for r in samples]
        if any(b < a for a, b in zip(ticks, ticks[1:])):
            failures['CPU_counter_reversed'] += 1
            valid = False
        rates = {r.get('CPU_ticks_per_second') for r in rows}
        if len(rates) != 1 or None in rates or next(iter(rates)) <= 0:
            raise ValueError('CPU tick frequency missing or changed')
        cores = (ticks[-1] - ticks[0]) / next(iter(rates)) / seconds if valid else None
        role = original['comm']
        if valid:
            roles[role] += cores
        complete &= valid
        per_process.append(dict(pid=pid, comm=role, identity_and_counter_coverage=valid,
            average_cores=cores, valid_samples=len(samples), errors=dict(failures),
            sampled_states=dict(Counter(r['state'] for r in samples))))
    if not expected:
        complete = False
    total = (cpu_last['usage_usec'] - cpu_first['usage_usec']) / 1e6 / seconds
    serving = sum(roles.values()) if complete else None
    pressure = {}
    for field in ('io_pressure', 'memory_pressure'):
        parse = lambda text: {line.split()[0]: int(line.split('total=')[1]) for line in text.splitlines()}
        a, b = parse(first[field]), parse(last[field])
        if a.keys() != b.keys() or any(b[k] < a[k] for k in a):
            raise ValueError('Pressure counter changed or reversed')
        pressure[field] = {k: 100 * (b[k] - a[k]) / 1e6 / seconds for k in a}
    return dict(observation_seconds=seconds, samples=len(rows),
        cgroup_average_cores=total, complete_serving_coverage=complete,
        original_serving_average_cores=serving, serving_roles_average_cores=dict(roles),
        actor_tool_and_other_residual_cores=total - serving if complete else None,
        controller_average_cores=(last['host_process_CPU_ns'] - first['host_process_CPU_ns']) / 1e9 / seconds,
        throttled_periods=cpu_last['nr_throttled'] - cpu_first['nr_throttled'],
        pressure_wall_percent=pressure, max_memory_GiB=max(r['memory_current'] for r in rows) / 2**30,
        per_process=per_process,
        scope='Original owned serving processes only; birth-time/cgroup guards are recorded by the collector. '
            'CPU deltas use the same two sampled host endpoints, whose sequential reads have small clock skew. '
            'Residual includes actors, tools and other container descendants, not a direct actor measurement. '
            'State counts are sampled observations, not state residence time. RSS is not summed. '
            'This host sample span does not replace the full performance interval or prove a bottleneck.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    window = json.loads((args.run / 'performance/window.json').read_text())
    rows = [json.loads(line) for line in (args.run / 'performance/host_resources.jsonl').read_text().splitlines()]
    rows = [r for r in rows if window['start_monotonic'] <= r['monotonic_ns'] / 1e9 <= window['end_monotonic']]
    original = json.loads((args.run / 'server_processes.json').read_text())['processes']
    args.output.write_text(json.dumps(summarize(rows, original), indent=2) + '\n')
