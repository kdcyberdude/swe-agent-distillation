"""Audit native four-draft acceptance; describe a conditional deeper-draft scenario."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from inference_adk_qat_mtp_metrics import native_counter_evidence


def summarize(samples):
    native = native_counter_evidence(samples)
    per_rank = []
    for rank, entry in enumerate(native['per_rank']):
        counters = entry['counters']
        drafts = counters['num_drafts']['delta']
        proposed = counters['num_draft_tokens']['delta']
        accepted = counters['num_accepted_tokens']['delta']
        if proposed != 4 * drafts:
            raise ValueError('Require actual four-token proposals, without extrapolating partial drafts')
        positions = []
        for position in range(4):
            values = []
            for sample in samples:
                matches = [value for key, value in sample['metrics'].items()
                    if key.split('{')[0] == 'vllm:spec_decode_num_accepted_tokens_per_pos_total'
                    and re.search(r'(?:\{|,)engine="'+str(rank)+r'"(?:,|})', key)
                    and re.search(r'(?:\{|,)position="'+str(position)+r'"(?:,|})', key)]
                if len(matches) != 1:
                    raise ValueError('Require exactly one series for every rank and draft position')
                values += matches
            if any(not math.isfinite(v) or v < 0 or int(v) != v for v in values):
                raise ValueError('Invalid native position counter')
            if any(b < a for a, b in zip(values, values[1:])):
                raise ValueError('Native position counter reset')
            positions.append(values[-1] - values[0])
        if (sum(positions) != accepted or positions[0] > drafts
                or any(b > a for a, b in zip(positions, positions[1:]))):
            raise ValueError('Native acceptance totals or prefix-survival conservation failed')
        per_rank.append(dict(rank=rank, drafts=drafts, proposed=proposed,
            accepted=accepted, accepted_per_position=positions))
    drafts = sum(r['drafts'] for r in per_rank)
    positions = [sum(r['accepted_per_position'][i] for r in per_rank) for i in range(4)]
    return dict(per_rank=per_rank, drafts=drafts, accepted_per_position=positions,
        probability_of_accepting_through_position=[n / drafts for n in positions],
        mean_accepted_proposals=sum(positions) / drafts,
        scope='Native cumulative counters between observed interior scrapes. Descriptive proposal '
              'survival, not emitted-token reconciliation, useful FLOPs, task quality or MFU.')


def scenario(acceptance, proposer_share):
    if not math.isfinite(proposer_share) or not 0 <= proposer_share <= 1:
        raise ValueError('Invalid proposer phase share')
    probabilities = acceptance['probability_of_accepting_through_position']
    current = 1 + sum(probabilities)
    future_maximum = current + 4 * probabilities[-1]
    return dict(four_draft_round_token_proxy=current,
        eight_draft_round_token_proxy_maximum=future_maximum,
        assumed_eight_to_four_round_cost=1 + proposer_share,
        conditional_generation_speed_ratio_maximum=future_maximum / current / (1 + proposer_share),
        assumptions=['Unchanged first four proposal survival probabilities.',
            'Each later proposal survives no more often than the fourth.',
            'One bonus target token per round; ignores termination and output caps.',
            'Assistant cost doubles from four to eight; target/head/gaps cost stays flat.',
            'The separate24-context phase proportions transfer to this different ADK workload.'],
        scope='Conditional fixed-work sensitivity only. Neither measured eight-draft behavior nor '
              'a hardware/speed bound. Native compatibility, q9 arithmetic/performance, scheduling '
              'and quality remain untested; no serving or verifier change is admitted.')


def run(plan, output):
    spec = json.loads(plan.read_text())
    for name, digest in spec['source_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'CPU_tests.log').open('x') as log:
        subprocess.run([sys.executable, '-m', 'unittest', spec['tests']],
            stdout=log, stderr=subprocess.STDOUT, check=True)
    record = Path(spec['record'])
    receipt = json.loads(Path(spec['GPU_receipt']).read_text())
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    run = Path(spec['run'])
    manifest = json.loads((record / 'hardware_artifact_manifest.json').read_text())
    for path in (run / 'performance/window.json', run / 'performance/server_metrics.jsonl'):
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        assert path.stat().st_size == manifest[str(path)]['bytes']
        assert digest == manifest[str(path)]['sha256']
    window = json.loads((run / 'performance/window.json').read_text())
    lo, hi = window['start_monotonic'], window['end_monotonic']
    samples = []
    with (run / 'performance/server_metrics.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['before']['monotonic_ns'] / 1e9 >= lo and row['after']['monotonic_ns'] / 1e9 <= hi and 'metrics' in row:
                samples.append(dict(before=row['before'], after=row['after'],
                    metrics={k:v for k,v in row['metrics'].items() if 'spec_decode_' in k}))
    acceptance = summarize(samples)
    phase = json.loads(Path(spec['phase_closure']).read_text())
    assert phase['passed'] and phase['native_repeat_tokens_equal']
    estimate = scenario(acceptance, phase['full_decode']['phase_percent']['proposer_ms'] / 100)
    result = dict(passed=True, acceptance=acceptance, conditional_depth8=estimate,
        samples=len(samples), first_scrape=samples[0]['before'], last_scrape=samples[-1]['after'],
        raw_source_sha256=manifest[str(run / 'performance/server_metrics.jsonl')]['sha256'],
        source_sha256=spec['source_sha256'], serving_policy_changed=False,
        limitation='No extra proposed token earns useful MFU credit. The failed V476 context/error '
                   'gate and all original quality/sustained gates remain unchanged.')
    (output / 'acceptance.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, samples=len(samples),
        acceptance_probabilities=acceptance['probability_of_accepting_through_position'],
        conditional_generation_speed_ratio_maximum=estimate['conditional_generation_speed_ratio_maximum'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.plan, args.output)
