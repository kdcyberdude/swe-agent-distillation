"""Independently derive timings from retained repetitions, without FLOP credit."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
NAMES = ('native_before', 'fast_prefill', 'native_after')
CASES = (('cold128', 128, 0., 1.), ('cold1', 1, 0., 1.), ('cold2', 2, 0., 1.),
    ('cold17', 17, 0., 1.), ('cached_sample128', 128, .2, .95))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(arch):
    record = BASE / f'runs_fast_prefill_MTP4_{arch}_timing_v374'
    closed = read(record / 'closed_audit_v375.json')
    path = record / 'outputs/timings.json'
    samples = read(path) if path.exists() else []
    seen = set()
    for sample in samples:
        key = sample['phase'], sample['group'], sample['repeat']
        assert key not in seen and key[0] in NAMES and key[1] in ('cold', 'cached') and key[2] in range(4)
        seen.add(key)
        assert math.isfinite(sample['seconds']) and sample['seconds'] > 0
        assert sample['warmup'] == (sample['repeat'] == 0)
        cases = CASES[:4] if sample['group'] == 'cold' else CASES[4:]
        assert len(sample['responses']) == len(cases)
        for row, case in zip(sample['responses'], cases, strict=True):
            assert tuple(row[k] for k in ('case', 'cap', 'temperature', 'top_p')) == case
            assert row['seed'] == 42 and row['prompt_tokens'] == 12120
            assert row['generated_tokens'] == len(row['output_token_ids']) and 0 < row['generated_tokens'] <= row['cap']
            assert row['finish_reason'] in ('stop', 'length') and 0 <= row['cached_tokens'] < row['prompt_tokens']
    result_path = record / 'outputs/timing_summary.json'
    groups, latencies = [], []
    if result_path.exists():
        reported = read(result_path)
        assert len(samples) == 24 and reported['measured_samples'] == 18 and reported['warmup_samples'] == 6
        assert all(s['repeat_identity_passed'] for s in samples)
        phases = read(record / 'outputs/phases.json')
        for sample in samples:
            phase = phases[NAMES.index(sample['phase'])]
            expected = phase['responses'][:4] if sample['group'] == 'cold' else phase['responses'][4:]
            assert [{k: v for k, v in row.items() if k != 'metrics'} for row in sample['responses']] == expected
        for index, group in enumerate(('cold', 'cached')):
            chosen = [s for s in samples if s['group'] == group and s['repeat'] > 0]
            seconds = {name: median(s['seconds'] for s in chosen if s['phase'] == name) for name in NAMES}
            reference = [{k: v for k, v in row.items() if k != 'metrics'} for row in chosen[0]['responses']]
            matched = all([{k: v for k, v in r.items() if k != 'metrics'} for r in s['responses']] == reference for s in chosen)
            tokens = sum(r['generated_tokens'] for r in reference)
            uncached = sum(r['prompt_tokens'] - r['cached_tokens'] for r in reference)
            derived = dict(group=group, outputs_stops_cache_work_matched=matched, median_seconds=seconds,
                speedup_vs_native_before=seconds[NAMES[0]] / seconds[NAMES[1]],
                speedup_vs_native_after=seconds[NAMES[2]] / seconds[NAMES[1]],
                sampled_output_tokens_per_wall_second={k: tokens / v for k, v in seconds.items()},
                uncached_prompt_tokens_per_wall_second={k: uncached / v for k, v in seconds.items()},
                generated_tokens_per_sample=tokens, uncached_prompt_tokens_per_sample=uncached)
            assert derived == reported['groups'][index]
            groups.append(derived)
        assert reported['passed'] == all(g['outputs_stops_cache_work_matched'] for g in groups)
        for name in NAMES:
            for case, *_ in CASES:
                rows = [r for s in samples if s['phase'] == name and not s['warmup']
                    for r in s['responses'] if r['case'] == case]
                usable = [r for r in rows if r['metrics'] and
                    0 < r['metrics']['scheduled_ts'] <= r['metrics']['first_token_ts'] <= r['metrics']['last_token_ts']
                    and r['metrics']['num_generation_tokens'] == r['generated_tokens']]
                prefill = [r['metrics']['first_token_ts'] - r['metrics']['scheduled_ts'] for r in usable]
                decode = [r['metrics']['last_token_ts'] - r['metrics']['first_token_ts'] for r in usable]
                rates = [(r['generated_tokens'] - 1) / d for r, d in zip(usable, decode, strict=True) if d > 0 and r['generated_tokens'] > 1]
                latencies.append(dict(phase=name, case=case, usable_samples=len(usable),
                    median_native_prefill_seconds=median(prefill) if prefill else None,
                    median_native_decode_seconds=median(decode) if decode else None,
                    median_request_decode_tokens_per_second=median(rates) if rates else None))
    return dict(architecture=arch, original_exit_code=closed['original_receipt']['exit_code'],
        retained_samples=len(samples), complete_matched_timing=bool(groups and closed['compatibility_witness_passed']),
        groups=groups, native_request_latencies=latencies,
        inputs_sha256={str(p): sha(p) for p in (path, result_path, record / 'closed_audit_v375.json') if p.exists()},
        auditor_sha256=sha(Path(__file__)),
        scope='Recompute raw retained timings and compare each warm-up/measured response against the '
            'independently audited phase outputs/cache work. Native request prefill/decode timestamps '
            'are per request and may overlap. Rates are not whole-server throughput. No useful-FLOP, '
            'power/bandwidth, full task-quality,32K occupancy or sustained MFU qualification.')


if __name__ == '__main__':
    reports = [audit(arch) for arch in ('sm120', 'sm89')]
    with (HERE / 'timing_audit_v376.json').open('x') as stream:
        stream.write(json.dumps(reports, indent=2) + '\n')
    print(json.dumps([dict(architecture=r['architecture'], complete=r['complete_matched_timing'],
        samples=r['retained_samples'], groups=r['groups']) for r in reports]))
