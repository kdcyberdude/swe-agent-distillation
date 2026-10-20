"""Describe actual late-draft acceptance without treating it as useful work."""
import hashlib
import json
import math
from pathlib import Path
import re
import resource
import signal

BASE = Path(__file__).resolve().parents[1]
CONTROL = BASE / 'preparation/native_prefill32768_graph640_mem97_wm3_fd_v583'
OUTPUT = BASE / 'preparation/draft_position_cost_v502_cache'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    audit = read(CONTROL / 'closed_audit_v583.json')
    assert audit['valid_short_screen']
    assert not any(audit['campaign_preemptions_by_rank'].values())
    run = Path(audit['run'])
    record = BASE / 'runs_native_prefill32768_graph640_mem97_wm3_fd_v583' / run.name
    source = run / 'performance/server_metrics.jsonl'
    identity = read(record / 'hardware_artifact_manifest.json')[str(source)]
    assert source.stat().st_size == identity['bytes'] and sha(source) == identity['sha256']
    window = read(run / 'performance/window.json')
    begin, end = window['start_monotonic'], window['end_monotonic']
    first, previous, samples = None, None, 0
    first_clock = last_clock = None
    with source.open() as stream:
        for line in stream:
            row = json.loads(line)
            clock = row['after']['monotonic_ns'] / 1e9
            if not begin <= clock <= end or 'metrics' not in row:
                continue
            counters = {key: value for key, value in row['metrics'].items()
                        if key.startswith('vllm:spec_decode_num_')}
            assert len(counters) == 42
            assert all(math.isfinite(value) and value >= 0 for value in counters.values())
            if previous is not None:
                assert counters.keys() == previous.keys()
                assert all(value >= previous[key] for key, value in counters.items())
            else:
                first, first_clock = counters, clock
            previous, last_clock = counters, clock
            samples += 1
    assert samples >= 2
    native = {row['rank']: row['counters']
              for row in audit['native_speculation_counter_evidence']['per_rank']}
    per_rank = []
    for rank in range(6):
        def series(stem, position=None):
            matches = [key for key in first if key.split('{')[0] == 'vllm:spec_decode_' + stem
                       and re.search(r'(?:\{|,)engine="' + str(rank) + r'"(?:,|})', key)
                       and (position is None or f'position="{position}"' in key)]
            assert len(matches) == 1
            key = matches[0]
            return dict(first=first[key], last=previous[key], delta=previous[key] - first[key])

        totals = {name: series(name + '_total')
                  for name in ('num_drafts', 'num_draft_tokens', 'num_accepted_tokens')}
        for name, values in totals.items():
            assert all(values[key] == native[rank][name][key] for key in values)
        positions = [series('num_accepted_tokens_per_pos_total', position) for position in range(4)]
        accepted = [row['delta'] for row in positions]
        drafts, proposed = totals['num_drafts']['delta'], totals['num_draft_tokens']['delta']
        assert drafts > 0 and proposed <= 4 * drafts
        assert drafts >= accepted[0] >= accepted[1] >= accepted[2] >= accepted[3] >= 0
        assert sum(accepted) == totals['num_accepted_tokens']['delta'] <= proposed
        per_rank.append(dict(rank=rank, native_counter_totals=totals,
            accepted_positions=positions, accepted_at_position_per_draft=[value / drafts for value in accepted],
            last_two_fraction_of_native_accepted=sum(accepted[2:]) / sum(accepted)))
    accepted = [sum(row['accepted_positions'][p]['delta'] for row in per_rank) for p in range(4)]
    drafts = sum(row['native_counter_totals']['num_drafts']['delta'] for row in per_rank)
    report = dict(passed=True, source=str(source), source_identity=identity, samples=samples,
        actual_counter_interval=[first_clock, last_clock], original_measurement_interval=[begin, end],
        per_rank=per_rank, aggregate=dict(drafts=drafts, accepted_by_position=accepted,
            accepted_at_position_per_draft=[value / drafts for value in accepted],
            last_two_fraction_of_native_accepted=sum(accepted[2:]) / sum(accepted)),
        original_independent_counter_totals_reproduced=True,
        source_sha256={str(path): sha(path) for path in
            (Path(__file__), CONTROL / 'closed_audit_v583.json', record / 'hardware_artifact_manifest.json')},
        scope='Native pre-stop/length-trimming speculative acceptance counters only. '
              'All positions conserve against the original closed totals. These are not '
              'committed outputs, useful FLOPs, measured verification cost or a two-draft '
              'counterfactual. Changing draft depth changes execution and dynamic trajectories; '
              'only the separately admitted MTP2 screen can measure its result. No quality, '
              'speedup, MFU or whole-job cost promotion.')
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / 'native_positions.json').open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['aggregate'], indent=2))
