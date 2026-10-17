"""Diagnostic whole-cycle budgets and native prefill/decode attribution."""
import argparse
import json
from pathlib import Path


def summarize(ranks, capacity_tflops):
    if len(ranks) != 6 or sorted(r['rank'] for r in ranks) != list(range(6)):
        raise ValueError('Six distinct GSPO rank records required')
    if capacity_tflops <= 0:
        raise ValueError('Positive unchanged hardware denominator required')
    capacity = capacity_tflops * 1e12
    report = dict(diagnostic=True, sustained_qualified=False,
        training_quality_qualified=False, capacity_tflops=capacity_tflops,
        scope='Phase spans and hypothetical budgets; no speedup or milestone qualification',
        cycles=[], generation_profiles=[])
    for index in range(min(len(r['steps']) for r in ranks)):
        steps = [r['steps'][index] for r in ranks]
        low, high = min(s['start'] for s in steps), max(s['end'] for s in steps)
        if high <= low:
            raise ValueError('Positive whole-cycle wall time required')
        rank_phases, work = [], 0
        for r, step in zip(ranks, steps, strict=True):
            stop = r['steps'][index + 1]['event_cursor'] if index + 1 < len(r['steps']) else len(r['events'])
            events = [e for e in r['events'][step['event_cursor']:stop] if e['end'] <= step['end']]
            work += sum(e['useful_flops_estimate'] for e in events)
            phases = {p: sum(e['end'] - e['start'] for e in events if e['phase'] == p)
                      for p in ('generation', 'learner', 'reward', 'policy_evaluation')}
            rank_phases.append(dict(rank=r['rank'], **phases))
        report['cycles'].append(dict(step=index + 1, seconds=high - low,
            useful_flops_estimate=work, approximate_mfu_percent=100 * work / (capacity * (high - low)),
            maximum_seconds_for_mfu50=work / (capacity * .5),
            required_speedup_for_mfu50=(high - low) * capacity * .5 / work if work else None,
            rank_phase_seconds=rank_phases,
            useful_update_on_every_rank=all(s['useful_update'] for s in steps)))
    for rank in ranks:
        for group in rank.get('generation_profiles', []):
            phases = []
            for phase in ('prefill', 'decode'):
                calls = [c for c in group['calls'] if c['phase'] == phase]
                phases.append(dict(phase=phase, calls=len(calls),
                    batch_query_tokens=sum(c['batch'] * c['query_tokens'] for c in calls),
                    cuda_stream_seconds=sum(c['cuda_seconds'] for c in calls),
                    host_call_seconds=sum(c['host_seconds'] for c in calls)))
            report['generation_profiles'].append(dict(rank=rank['rank'], step=group['step'],
                response_start=group['response_start'], closed=group['closed'],
                traced='trace' in group, phases=phases))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    ranks = [json.loads((args.job / f'worker/consumer/run/rank{i}/result.json').read_text()) for i in range(6)]
    manifest = json.loads((args.job / 'job.json').read_text())
    references_path, = [p for p in manifest['source_sha256'] if Path(p).name == 'references.json']
    references = json.loads((args.job / 'sources' / manifest['source_sha256'][references_path]).read_text())
    capacity = sum(references['gpus'][name]['dense_bf16_fp32_acc_tflops']
                   for name in references['installed']['training_gpu_models'])
    report = dict(job=str(args.job), **summarize(ranks, capacity))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
