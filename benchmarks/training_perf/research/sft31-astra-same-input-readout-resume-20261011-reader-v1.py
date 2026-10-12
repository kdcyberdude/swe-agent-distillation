"""Read only compact operation JSON and terminal receipt; never load operands."""
import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    path = Path(path).resolve()
    if path.suffix != '.json' or path.stat().st_size > 2**20:
        raise ValueError('Compact JSON only, at most 1MiB each')
    raw = path.read_bytes()
    return json.loads(raw), dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def summarize(report, receipt):
    rows = []
    for case in report['cases']:
        for comparison in ('current_GF_vs_FP32', 'native_replica32_vs_FP32', 'native_vs_current'):
            for component, result in case[comparison].items():
                outliers = result['first32_outliers']
                strongest = sorted(outliers, key=lambda o: abs(o['observed'] - o['reference']) / o['limit'], reverse=True)[:3]
                rows.append(dict(layer=case['layer'], comparison=comparison, component=component,
                    **{k: result[k] for k in ('finite', 'relative_L2', 'maximum_absolute_error',
                       'coordinate_failures', 'row_failures', 'zero_reference_coordinate_nonzero', 'diagnostic_screen_pass')},
                    coordinate_count=(32 if component in ('Y', 'gQ') else 16)*1627*256,
                    query0_outliers_in_first32=sum(o['index'][2] == 0 for o in outliers) if component == 'gQ' else None,
                    strongest_within_first32=strongest))
    return dict(status=report['status'], terminal_receipt=receipt,
        GPU_UUID=report['GPU_UUID'], payload=report['capture_payload'],
        independent_payload_hash=report['independent_payload_hash'],
        new_payload_read_passes=report['new_payload_read_passes'],
        all_current_components_exact_to_capture=all(
            case['current_vs_captured'][name]['exact'] for case in report['cases'] for name in ('Y', 'gQ', 'gK', 'gV')),
        repeat_details=[dict(layer=case['layer'], exact={name: item['exact']
            for name, item in case['current_vs_captured'].items()}) for case in report['cases']],
        errors=rows, qualification=report['qualification'],
        limitations=['first32 outliers are lexicographic, not global largest errors',
            'FP32 oracle uncertainty is unqualified',
            'historical thresholds are diagnostic only; no numerical or training promotion'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', required=True)
    parser.add_argument('--receipt', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report, report_pin = read(args.report)
    receipt, receipt_pin = read(args.receipt)
    result = summarize(report, receipt)
    result['source_metadata'] = dict(report=report_pin, receipt=receipt_pin)
    with Path(args.output).open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
