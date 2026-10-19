"""Audit actual first-setup cache selections against native stage/window receipts."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from inference_adk_setup_stage_readout import distribution, validate


def selections(rows, observer_sha256, manifest_sha256):
    stages = validate(rows, observer_sha256)
    events = [(i, r) for i, r in enumerate(rows) if r.get('type') == 'native_snapshot_copy']
    for _, event in events:
        if event['event'] not in ('private_copy', 'native_fallback'):
            raise ValueError('Unknown cache selection')
        if event['event'] == 'private_copy' and event['manifest_sha256'] != manifest_sha256:
            raise ValueError('Wrong cache manifest')
    if stages is None:
        if events:
            raise ValueError('Cache selection without native setup observation')
        return None
    extracts = [(i, r) for i, r in enumerate(rows)
                if r.get('type') == 'setup_stage' and r['stage'] == 'extract_snapshot']
    if not extracts:
        return dict(stages=stages, selection=None, extraction=None,
                    unpaired_selections=[r for _, r in events])
    index, extraction = extracts[0]
    previous = max(i for i, r in enumerate(rows[:index])
                   if r.get('type') == 'setup_stage')
    if any(not previous < i < index for i, _ in events) or len(events) > 1:
        raise ValueError('Cache selection is not inside the first extraction call')
    if extraction['outcome'] == 'complete' and len(events) != 1:
        raise ValueError('Completed extraction without one cache selection')
    event = events[0][1] if events else None
    if event and event['instance_id'] != extraction['episode'].split('--')[0]:
        raise ValueError('Cache selection belongs to a different task')
    return dict(stages=stages, selection=event, extraction=extraction, unpaired_selections=[])


def run(plan, output):
    for path, expected in plan['source_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    receipt = json.loads(Path(plan['GPU_receipt']).read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_snapshot_cache_readout',
            'benchmarks.training_perf.test_inference_adk_setup_stage_readout'],
            stdout=log, stderr=subprocess.STDOUT, check=True)
    root = Path(plan['run'])
    window = json.loads((root / 'performance/window.json').read_text())
    lo, hi = window['start_monotonic'] * 1e9, window['end_monotonic'] * 1e9
    paths = sorted((root / 'episodes').glob('*/actor_stderr.log'))
    paths += sorted((root / 'prior_attempts').glob('*/*/actor_stderr.log'))
    counts, measured, outcomes = collections.Counter(), collections.Counter(), collections.Counter()
    by_stage, inputs, unpaired, partial = collections.defaultdict(list), [], [], []
    for path in paths:
        rows, size, digest, reason = [], 0, hashlib.sha256(), 'EOF'
        with path.open('rb') as stream:
            for line in stream:
                size += len(line); digest.update(line)
                if any(tag in line for tag in (b'setup_stage', b'setup_admission', b'native_snapshot_copy')):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if row.get('type') in ('setup_stage_header', 'setup_stage', 'setup_admission', 'native_snapshot_copy'):
                        rows.append(row)
                        if row.get('event') == 'released':
                            reason = 'gate_released'; break
                if size > 4 * 2**20:
                    reason = 'prefix_bound'; break
        parsed = selections(rows, plan['observer_sha256'], plan['manifest_sha256'])
        if parsed is None:
            counts['unobserved_actor_logs'] += 1; continue
        inputs.append(dict(path=str(path), prefix_bytes=size, prefix_sha256=digest.hexdigest(), end_reason=reason))
        counts['observed_first_setups'] += 1
        for stage in parsed['stages']['stages']:
            if lo <= stage['start_ns'] <= stage['end_ns'] <= hi:
                by_stage[stage['stage']].append(stage)
        unpaired.extend(dict(path=str(path), event=r) for r in parsed['unpaired_selections'])
        extraction, event = parsed['extraction'], parsed['selection']
        if extraction is None:
            counts['extraction_not_observed'] += 1; continue
        outcomes[extraction['outcome']] += 1
        key = event['event'] if event else 'no_selection'
        counts[key] += 1
        if lo <= extraction['start_ns'] <= extraction['end_ns'] <= hi:
            measured[key] += 1
        if extraction['outcome'] != 'complete':
            partial.append(dict(path=str(path), stage=extraction,
                                end_relative_to_window_seconds=(extraction['end_ns']-hi)/1e9))
    result = dict(passed=True, actor_logs=len(paths), first_setup_counts=dict(counts),
        fully_contained_extraction_selections=dict(measured), extraction_outcomes=dict(outcomes),
        unpaired_selections=unpaired, partial_extractions=partial, inputs=inputs,
        measured_stages={name: dict(wall_seconds=distribution([(r['end_ns']-r['start_ns'])/1e9 for r in rows]),
            cpu_seconds=distribution([r['resource_deltas']['cpu_seconds'] for r in rows]))
            for name, rows in by_stage.items()},
        source_sha256=plan['source_sha256'], observer_sha256=plan['observer_sha256'],
        cache_manifest_sha256=plan['manifest_sha256'], measured_seconds=(hi-lo)/1e9,
        scope='First native setup prefixes only, ending at first gate release. Cache events have no '
            'clock: measured selections are paired by log order with the enclosing complete native '
            'extraction span. Partial/unobserved work remains explicit. Concurrent stage sums are not '
            'wall-window fractions or causal speedups. No model-quality or sustained-MFU qualification.')
    (output / 'cache_selections.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('inputs', 'source_sha256', 'partial_extractions')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.plan.read_text()), args.output)
