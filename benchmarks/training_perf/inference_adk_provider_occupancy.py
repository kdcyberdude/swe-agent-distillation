"""Audit observed provider/preflight wall occupancy using timestamps only."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


def occupancy(intervals, begin, end):
    assert begin < end
    events = collections.Counter({begin: 0, end: 0})
    expected = 0
    for left, right in intervals:
        assert left <= right
        left, right = max(left, begin), min(right, end)
        if left >= right:
            continue
        events[left] += 1; events[right] -= 1
        expected += right - left
    active = area = empty = maximum = 0
    previous = begin
    for point, delta in sorted(events.items()):
        area += active * (point - previous)
        if active == 0:
            empty += point - previous
        active += delta
        assert active >= 0
        maximum = max(maximum, active)
        previous = point
    assert active == 0 and area == expected
    return dict(mean_outstanding=area / (end - begin), maximum_outstanding=maximum,
        empty_wall_fraction=empty / (end - begin), call_wall_seconds=area / 1e9)


def timestamps(data):
    calls = {}
    for line in data.splitlines():
        row = json.loads(line)
        kind = row['type']
        if kind not in ('start', 'finish', 'error'):
            continue
        call = calls.setdefault(row['call_id'], {})
        field = 'start' if kind == 'start' else 'terminal'
        # Do not retain parameters, messages, tools, code, tokens or response payloads.
        value = ((row['client_started_ns'], row['model_started_ns']) if kind == 'start'
            else (row['finished_ns'], kind))
        assert field not in call or call[field] == value
        call[field] = value
    return calls


def run(spec, output):
    root = Path(__file__).resolve().parents[2]
    for name, digest in spec['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as stream:
        subprocess.run([sys.executable, '-B', '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_provider_occupancy'], check=True,
            stdout=stream, stderr=subprocess.STDOUT)
    index = json.loads(Path(spec['index']).read_text())
    window = json.loads(Path(spec['occupancy']).read_text())['window']
    begin, end = (round(window[key] * 1e9) for key in ('start_monotonic', 'end_monotonic'))
    checked, calls, lanes = {}, {}, set()
    checked_bytes = 0
    for snapshot in index['snapshots']:
        source = snapshot['source_directory']
        match = re.search(r'--r(\d+)-lane(\d+)(?:/|$)', source)
        assert match, 'Missing original actor affinity'
        rank, lane = map(int, match.groups()); lanes.add((rank, lane))
        path = root / snapshot['manifest']; manifest = json.loads(path.read_text())
        assert manifest['snapshot_sha256'] == snapshot['snapshot_sha256']
        stored = manifest['files'].get('provider_calls.jsonl')
        if stored is None:
            continue
        digest = stored['sha256']
        if digest not in checked:
            assert stored['stored_paths'] == ['provider_calls.jsonl'] and stored['bytes'] < 64 * 2**20
            checked_bytes += stored['bytes']; assert checked_bytes < 400 * 2**20
            data = (path.parent / 'provider_calls.jsonl').read_bytes()
            assert len(data) == stored['bytes'] and hashlib.sha256(data).hexdigest() == digest
            checked[digest] = timestamps(data)
        for call_id, fields in checked[digest].items():
            # Retention can rename episodes to prior_attempts; affinity and call ID remain stable.
            target = calls.setdefault((rank, lane, call_id), dict(rank=rank, lane=lane))
            for name, value in fields.items():
                assert name not in target or target[name] == value
                target[name] = value
    assert lanes == {(rank, lane) for rank in range(6) for lane in range(128)}
    reports = []
    for rank in range(6):
        preflight, complete, unclosed = [], [], []
        terminal_without_start = started = 0
        for call in calls.values():
            if call['rank'] != rank:
                continue
            if 'start' not in call:
                terminal_without_start += 1
                continue
            client, model = call['start']; assert client <= model
            started += 1; preflight.append((client, model))
            if 'terminal' in call:
                finish, _ = call['terminal']; assert model <= finish
                complete.append((model, finish))
            elif model < end:
                unclosed.append((model, end))
        reports.append(dict(rank=rank, observed_starts=started,
            terminal_without_start=terminal_without_start, unclosed_starts_before_end=len(unclosed),
            preflight=occupancy(preflight, begin, end),
            provider_complete_intervals=occupancy(complete, begin, end),
            provider_with_unclosed_upper_bound=occupancy(complete + unclosed, begin, end)))
    result = dict(passed=True, measured_seconds=(end - begin) / 1e9, per_rank=reports,
        retained_snapshots=len(index['snapshots']), unique_provider_files_checked=len(checked),
        provider_bytes_checked=checked_bytes, deduplicated_calls=len(calls),
        index_sha256=hashlib.sha256(Path(spec['index']).read_bytes()).hexdigest(),
        scope='Timestamp-only caller wall occupancy. Preflight spans native tokenization/guard hooks, '
              'excluding earlier ADK message construction and unlogged budget failures. Provider intervals '
              'include HTTP/queue/model/response handling; they do not prove GPU execution or continuous '
              'GPU-ready supply. Missing terminals contribute zero lower bound and an explicit upper bound '
              'to window end. Incremental/renamed snapshots are deduplicated by original rank/lane/call ID; '
              'inconsistent timestamp duplicates abort. '
              'No private payloads emitted; no MFU credit, causal speedup or quality claim.')
    (output / 'occupancy.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(json.loads(args.plan.read_text()), args.output)
