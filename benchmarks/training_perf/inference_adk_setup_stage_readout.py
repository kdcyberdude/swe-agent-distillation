"""Summarize closed native setup spans without treating overlapping time as speedup."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from inference_adk_setup_stages import STAGES

NAMES = ['venv_start', *STAGES]


def validate(rows, expected):
    headers = [r for r in rows if r.get('type') == 'setup_stage_header']
    stages = [r for r in rows if r.get('type') == 'setup_stage']
    if not headers and not stages:
        return None
    if len(headers) != 1 or headers[0]['source_sha256'] != expected or headers[0]['stages'] != NAMES:
        raise ValueError('Missing, duplicate or changed observer header')
    if [r['stage'] for r in stages] != NAMES[:len(stages)]:
        raise ValueError('Duplicate, missing or reordered first native setup stages')
    previous = -1
    for row in stages:
        if not previous <= row['start_ns'] <= row['end_ns']:
            raise ValueError('Invalid or overlapping sequential native setup spans')
        if any(not math.isfinite(v) or v < 0 for v in row['resource_deltas'].values()):
            raise ValueError('Invalid native resource counter delta')
        previous = row['end_ns']
    acquired = [r['monotonic_ns'] for r in rows if r.get('event') == 'acquired']
    released = [r['monotonic_ns'] for r in rows if r.get('event') == 'released' and r.get('held')]
    if len(acquired) > 1 or len(released) > 1:
        raise ValueError('One first setup gate per actor required')
    if acquired and stages and stages[0]['end_ns'] > acquired[0]:
        raise ValueError('Native venv construction must precede the setup gate')
    gate = None
    if len(stages) == 8 and all(r['outcome'] == 'complete' for r in stages) and acquired and released:
        begin, end = acquired[0], released[0]
        quiescent = begin <= stages[1]['start_ns'] and stages[-1]['end_ns'] <= end
        if quiescent:
            useful = sum(r['end_ns'] - r['start_ns'] for r in stages[1:])
            residual = end - begin - useful
            if residual < 0: raise ValueError('Setup stage/gate duration conservation failed')
            gate = dict(start_ns=begin, end_ns=end, stage_ns=useful, residual_ns=residual)
    return dict(stages=stages, complete_quiescent_gate=gate)


def distribution(values):
    ordered = sorted(values)
    return dict(count=len(values), total=sum(values), mean=statistics.mean(values),
        median=statistics.median(values), p95=ordered[min(len(ordered)-1, int(.95*len(ordered)))],
        maximum=max(values)) if values else dict(count=0)


def run(spec, output):
    for name, digest in spec['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest',
            'benchmarks.training_perf.test_inference_adk_setup_stage_readout'], stdout=log, stderr=subprocess.STDOUT, check=True)
    receipt = json.loads(Path(spec['GPU_receipt']).read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    root = Path(spec['run']); window = json.loads((root / 'performance/window.json').read_text())
    lo, hi = window['start_monotonic']*1e9, window['end_monotonic']*1e9
    paths = sorted((root / 'episodes').glob('*/actor_stderr.log'))
    paths += sorted((root / 'prior_attempts').glob('*/*/actor_stderr.log'))
    inputs, parsed, outcomes, gates = [], [], collections.Counter(), []
    by_stage = {name: [] for name in NAMES}
    for path in paths:
        rows, size, digest, reason = [], 0, hashlib.sha256(), 'EOF'
        with path.open('rb') as stream:
            for line in stream:
                size += len(line); digest.update(line)
                if b'setup_stage' in line or b'setup_admission' in line:
                    try: row = json.loads(line)
                    except json.JSONDecodeError: continue
                    if row.get('type') in ('setup_stage_header', 'setup_stage', 'setup_admission'):
                        rows.append(row)
                        if row.get('event') == 'released': reason = 'gate_released'; break
                if size > 4*2**20: reason = 'prefix_bound'; break
        attempt = validate(rows, spec['observer_sha256'])
        if attempt is None: continue
        inputs.append(dict(path=str(path), prefix_bytes=size, prefix_sha256=digest.hexdigest(), end_reason=reason))
        parsed.append(attempt)
        for row in attempt['stages']:
            outcomes[row['outcome']] += 1
            if lo <= row['start_ns'] <= row['end_ns'] <= hi:
                by_stage[row['stage']].append(row)
        gate = attempt['complete_quiescent_gate']
        if gate and lo <= gate['start_ns'] <= gate['end_ns'] <= hi: gates.append(gate)
    result = dict(passed=True, measured_seconds=(hi-lo)/1e9, actor_logs=len(paths), observed_attempts=len(parsed),
        first_stage_outcomes=dict(outcomes), inputs=inputs,
        measured_stages={name: dict(wall_seconds=distribution([(r['end_ns']-r['start_ns'])/1e9 for r in rows]),
            cpu_seconds=distribution([r['resource_deltas']['cpu_seconds'] for r in rows]),
            input_blocks=distribution([r['resource_deltas']['input_blocks'] for r in rows]),
            output_blocks=distribution([r['resource_deltas']['output_blocks'] for r in rows])) for name,rows in by_stage.items()},
        fully_contained_complete_setup_gates=dict(count=len(gates),
            hold_seconds=distribution([(g['end_ns']-g['start_ns'])/1e9 for g in gates]),
            native_stage_seconds=distribution([g['stage_ns']/1e9 for g in gates]),
            between_stage_and_observer_seconds=distribution([g['residual_ns']/1e9 for g in gates])),
        observer_sha256=spec['observer_sha256'], source_sha256=spec['source_sha256'],
        scope='Fully contained first native setup spans only. Concurrent actors overlap: summed '
            'stage wall times are not wall-window fractions or removable time. Resource deltas '
            'include the process and reaped children; input/output blocks retain Linux native units. '
            'Gate residual includes dispatch, observer and other gaps and is not attributed. '
            'Cancelled/missing/crossing stages remain partial; no MFU, causality or quality promotion.')
    (output / 'stages.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('inputs','source_sha256','scope')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); run(json.loads(args.plan.read_text()), args.output)
