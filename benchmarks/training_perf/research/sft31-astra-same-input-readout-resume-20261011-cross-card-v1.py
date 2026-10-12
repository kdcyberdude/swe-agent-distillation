"""Compare two compact reports only; overlapping outliers are a partial sample."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--gpu5', required=True)
parser.add_argument('--gpu4', required=True)
parser.add_argument('--output', required=True)
args = parser.parse_args()
reports, pins = [], []
for path in (args.gpu5, args.gpu4):
    path = Path(path).resolve()
    if path.suffix != '.json' or path.stat().st_size > 2**20:
        raise ValueError('Compact JSON only')
    raw = path.read_bytes()
    reports.append(json.loads(raw))
    pins.append(dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
five, four = reports
rows, shifts, repeats = [], [], []
for a, b in zip(five['cases'], four['cases']):
    if a['layer'] != b['layer']:
        raise ValueError('Matched layers required')
    for component in ('Y', 'gQ', 'gK', 'gV'):
        repeat = b['current_vs_captured'][component]
        repeats.append(dict(layer=b['layer'], component=component,
            **{k: repeat[k] for k in ('exact', 'finite', 'relative_L2', 'maximum_absolute_error',
                'coordinate_failures', 'row_failures', 'zero_reference_coordinate_nonzero')}))
        for comparison in ('current_GF_vs_FP32', 'native_replica32_vs_FP32'):
            x, y = a[comparison][component], b[comparison][component]
            rows.append(dict(layer=a['layer'], component=component, comparison=comparison,
                gpu5={k: x[k] for k in ('finite', 'relative_L2', 'coordinate_failures', 'row_failures')},
                gpu4={k: y[k] for k in ('finite', 'relative_L2', 'coordinate_failures', 'row_failures')}))
            old = {tuple(o['index']): o for o in x['first32_outliers']}
            for o in y['first32_outliers']:
                prior = old.get(tuple(o['index']))
                if prior and prior['reference'] != o['reference']:
                    delta = abs(prior['reference'] - o['reference'])
                    shifts.append(dict(layer=a['layer'], component=component, comparison=comparison,
                        index=o['index'], gpu5_reference=prior['reference'], gpu4_reference=o['reference'],
                        absolute_difference=delta,
                        difference_over_larger_diagnostic_allowance=delta/max(prior['limit'], o['limit'])))
result = dict(input_reports=pins, same_payload_pin=five['capture_payload']==four['capture_payload'],
    producing_card_all_components_exact=all(c['current_vs_captured'][n]['exact'] for c in five['cases'] for n in ('Y','gQ','gK','gV')),
    cross_card_current_vs_producing_capture=repeats, errors=rows,
    largest_reference_shifts_among_overlapping_first32=sorted(shifts,
        key=lambda r:r['difference_over_larger_diagnostic_allowance'], reverse=True)[:8],
    qualification='Repeatability and diagnostic evidence only; all numerical/training/performance promotion held',
    limitations='No full-array cross-card reference comparison; observed shared outliers are a biased partial sample')
with Path(args.output).open('x') as handle:
    json.dump(result, handle, indent=2, allow_nan=False)
    handle.write('\n')
