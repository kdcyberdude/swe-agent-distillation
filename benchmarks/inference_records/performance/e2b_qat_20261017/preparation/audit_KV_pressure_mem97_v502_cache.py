"""Reproduce closed native pressure gauges and bracket every preemption rise."""
import hashlib
import json
import re
import statistics
from pathlib import Path


BASE = Path(__file__).resolve().parent
PREP = BASE / 'KV_pressure_mem97_v502_cache'
FIELDS = ('num_requests_running', 'num_requests_waiting',
          'kv_cache_usage_perc', 'num_preemptions_total')


def read(path):
    return json.loads(path.read_text())


def main():
    original = read(PREP / 'native_counter_readout.json')
    sources = {Path(path): expected for path, expected in original['source_sha256'].items()}
    for path, expected in sources.items():
        with path.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected, path
    metrics_path = next(path for path in sources if path.name == 'server_metrics.jsonl')
    window = read(next(path for path in sources if path.name == 'window.json'))
    measurement = read(next(path for path in sources if path.name == 'measurement.json'))
    receipt = read(next(path for path in sources if path.name == 'receipt.json'))
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert measurement['step_work']['valid'] is original['work_ledger_valid'] is False
    start, end = window['start_monotonic'], window['end_monotonic']
    origin = window['campaign_start_monotonic']
    samples = {rank: {scope: {field: [] for field in FIELDS}
                     for scope in ('campaign', 'measured')} for rank in range(6)}
    previous = {}
    events = []
    successes = errors = 0
    with metrics_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get('error'):
                errors += 1
                continue
            successes += 1
            now = row['after']['monotonic_ns'] / 1e9
            values = {rank: {} for rank in range(6)}
            for key, value in row.get('metrics', {}).items():
                for field in FIELDS:
                    if key.startswith('vllm:' + field + '{'):
                        # The retained parser preserves escaped quotes in labels.
                        match = re.search(r'engine=\\?"(\d+)\\?"', key)
                        assert match, key
                        rank = int(match.group(1))
                        assert field not in values[rank], (rank, field)
                        values[rank][field] = value
            for rank, gauges in values.items():
                for field, value in gauges.items():
                    samples[rank]['campaign'][field].append((now, value))
                    if start <= now <= end:
                        samples[rank]['measured'][field].append((now, value))
                if 'num_preemptions_total' not in gauges:
                    continue
                before = previous.get(rank)
                if before:
                    delta = gauges['num_preemptions_total'] - before['values']['num_preemptions_total']
                    assert delta >= 0, 'Native cumulative counter reset'
                    if delta:
                        events.append(dict(rank=rank, increase=delta,
                            measured=start <= now <= end,
                            campaign_seconds_bracket=[before['monotonic']-origin, now-origin],
                            previous=before['values'], observed=gauges))
                previous[rank] = dict(monotonic=now, values=gauges)
    assert successes == original['successful_metric_samples']
    assert errors == original['error_samples']
    verified = 0
    for rank in range(6):
        assert original['per_gpu'][rank]['rank'] == rank
        for scope in ('campaign', 'measured'):
            for field in FIELDS:
                series = samples[rank][scope][field]
                values = [value for _, value in series]
                actual = dict(samples=len(values), first=values[0], last=values[-1],
                    minimum=min(values), maximum=max(values), mean=statistics.mean(values))
                if field == 'num_preemptions_total':
                    first_rise = next((when-origin for (_, before), (when, after)
                        in zip(series, series[1:]) if after > before), None)
                    actual.update(increase=values[-1]-values[0],
                        first_observed_increase_campaign_seconds=first_rise)
                assert actual == original['per_gpu'][rank][scope][field], (rank, scope, field)
                verified += 1
    assert sum(event['increase'] for event in events) == 4
    assert {event['rank'] for event in events} == {2, 3}
    assert all(event['measured'] for event in events)
    result = dict(passed=True, independently_reproduced_fields=verified,
        source_sha256=original['source_sha256'], preemption_events=events,
        measurement_seconds=end-start,
        scope='Exact reproduction of closed native gauge statistics and all cumulative counter rises. '
              'Scrape brackets are not exact scheduler-event times. Co-occurring KV pressure does not '
              'establish causality, a safe future concurrency cap, optimal memory policy or task quality. '
              'The original invalid useful-work ledger remains rejected; no gates or runtime flags change.')
    with (PREP / 'independent_reproduction.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, fields=verified, events=len(events),
                          measured_preemptions=sum(event['increase'] for event in events))))


if __name__ == '__main__':
    main()
