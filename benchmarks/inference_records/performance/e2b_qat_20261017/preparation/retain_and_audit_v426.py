"""Rebin the immutable V312 work ledger; short bursts are not sustained MFU."""
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent.parent
ROOT = BASE.parents[3]
RECORD = BASE / 'runs_mtp4_M32_mem95_state15_v312/20261018T225056Z-34314951'
PREP = BASE / 'preparation/window_frontier_v426'
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_readout_10m import BF16_FP32_ACCUM_TFLOPS


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def accumulate(window, row):
    left, right = row['start_ns'] / 1e9, row['end_ns'] / 1e9
    if left > right:
        raise ValueError('Reversed step interval')
    if left >= window['end'] or right <= window['start']:
        return
    assert not row['invalid_requests']
    window['upper'] += row['useful_matrix_flops']
    if left >= window['start'] and right <= window['end']:
        window['lower'] += row['useful_matrix_flops']
        window['prefill'] += row['uncached_prefill_tokens']
        window['samples'] += row['sampled_tokens']


def new_window(start, end):
    return dict(start=start, end=end, lower=0, upper=0, prefill=0, samples=0, running=[])


def run():
    manifest = read(RECORD / 'hardware_artifact_manifest.json')
    measurement = read(RECORD / 'measurement.json')
    run = Path(read(RECORD / 'completion.json')['run'])
    window_file = run / 'performance/window.json'
    assert sha(window_file) == manifest[str(window_file)]['sha256']
    window = read(window_file)
    begin, end = window['start_monotonic'], window['end_monotonic']
    assert end - begin == 120 and window['warmup_seconds'] == 480
    widths = (1, 5, 10, 60, 120)
    bins = {width: [new_window(begin + i * width, begin + (i + 1) * width)
                    for i in range(120 // width)] for width in widths}
    verified, ranks, headers, steps = {}, set(), [], 0
    files = sorted(name for name in manifest if '/step_work/' in name)
    assert len(files) == 6
    for name in files:
        path = Path(name)
        assert path.stat().st_size == manifest[name]['bytes']
        digest = hashlib.sha256()
        header_count = 0
        with path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                row = json.loads(line)
                if row['type'] == 'metadata':
                    header_count += 1
                    assert row['rank'] not in ranks
                    ranks.add(row['rank'])
                    headers.append(row)
                    continue
                assert row['type'] == 'step'
                left, right = row['start_ns'] / 1e9, row['end_ns'] / 1e9
                assert left <= right
                if left >= end or right <= begin:
                    continue
                steps += 1
                for group in bins.values():
                    for entry in group:
                        accumulate(entry, row)
        assert header_count == 1 and digest.hexdigest() == manifest[name]['sha256']
        verified[name] = manifest[name]
    assert ranks == set(range(6)) and headers == measurement['step_work']['headers']
    server_file = run / 'performance/server_metrics.jsonl'
    digest = hashlib.sha256()
    samples, incomplete = 0, 0
    with server_file.open('rb') as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            stamp = row['after']['monotonic_ns'] / 1e9
            if not begin <= stamp < end:
                continue
            running = {}
            for key, value in row.get('metrics', {}).items():
                if key.startswith('vllm:num_requests_running{'):
                    match = re.search(r'engine="([0-5])"', key)
                    if match:
                        rank = int(match[1])
                        assert rank not in running
                        running[rank] = value
            if set(running) != set(range(6)):
                incomplete += 1
                continue
            samples += 1
            for group in bins.values():
                for entry in group:
                    if entry['start'] <= stamp < entry['end']:
                        entry['running'].append(sum(running.values()))
    assert digest.hexdigest() == manifest[str(server_file)]['sha256']
    verified[str(server_file)] = manifest[str(server_file)]
    verified[str(window_file)] = manifest[str(window_file)]
    peak = sum(BF16_FP32_ACCUM_TFLOPS) * 1e12
    output = {}
    for width, group in bins.items():
        rows = [dict(start_seconds=w['start'] - begin, seconds=width,
            lower_pct=100 * w['lower'] / (width * peak),
            upper_pct=100 * w['upper'] / (width * peak),
            uncached_prefill_fully_contained_tokens_per_second=w['prefill'] / width,
            sampled_fully_contained_tokens_per_second=w['samples'] / width,
            mean_total_running=statistics.mean(w['running']) if w['running'] else None,
            running_samples=len(w['running'])) for w in group]
        observed = [r for r in rows if r['mean_total_running'] is not None]
        correlation = None
        if (len(observed) >= 3 and len({r['mean_total_running'] for r in observed}) > 1
                and len({r['lower_pct'] for r in observed}) > 1):
            correlation = statistics.correlation([r['lower_pct'] for r in observed],
                [r['mean_total_running'] for r in observed])
        output[str(width)] = dict(rows=rows, max_lower_pct=max(r['lower_pct'] for r in rows),
            max_upper_pct=max(r['upper_pct'] for r in rows),
            lower_above_50=sum(r['lower_pct'] > 50 for r in rows),
            upper_below_50=sum(r['upper_pct'] < 50 for r in rows),
            running_vs_lower_Pearson_r=correlation)
    whole = output['120']['rows'][0]
    retained = measurement['step_work']
    assert whole['lower_pct'] == retained['lower_pct'] and whole['upper_pct'] == retained['upper_pct']
    assert whole['uncached_prefill_fully_contained_tokens_per_second'] == retained['uncached_prefill_tokens_per_wall_second']
    assert whole['sampled_fully_contained_tokens_per_second'] == retained['sampled_tokens_per_wall_second']
    for width, group in bins.items():
        assert sum(w['lower'] for w in group) <= bins[120][0]['lower']
        assert sum(w['upper'] for w in group) >= bins[120][0]['upper']
    result = dict(passed=True, source_run=str(run), source_files=verified, measured_steps=steps,
        complete_six_rank_server_samples=samples, incomplete_server_samples=incomplete,
        peak_BF16_FP32_accumulate_TFLOPS=peak / 1e12, windows=output,
        source_sha256=sha(Path(__file__)), full_window_exact_conservation=True,
        scope='Original V312120s ledger, unchanged whole-step boundary bounds and BF16 denominator. '
              'Short-bin lower bounds exclude crossing steps; upper bounds include each overlapping step. '
              'Running counts are asynchronously sampled, correlation is descriptive, and no causal '
              'supply claim or hardware ceiling follows. No new power/DRAM/PCIe window estimates, '
              'new inference, quality promotion or600s/all-ten-minute qualification.')
    with (PREP / 'closed_frontier.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({width: {k: v for k, v in row.items() if k != 'rows'}
                      for width, row in output.items()}, indent=2))
    return SimpleNamespace(RUN=run, RECORD=RECORD)


if __name__ == '__main__':
    audit = run()
