"""Reuse the retained vendor trace to rank unscoped local kernel costs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from small_sft_async_peer_forward_nsys_summary import describe, scope


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while chunk := handle.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    assert summary['passed'] and len(summary['rows']) == 6
    expected = {Path(p).name:h for p,h in summary['evidence_sha256'].items()}
    assert sha(args.trace) == expected[args.trace.name]
    windows = {}
    for device in range(6):
        frames = [f for f in summary['frames'] if f['device'] == device and f['cycle'] == 1]
        windows[device] = min(f['projected_ns'][0] for f in frames), max(f['projected_ns'][1] for f in frames)
    spans, names, categories = defaultdict(list), defaultdict(list), defaultdict(list)
    with args.trace.open() as handle:
        for row in csv.DictReader(handle):
            device = int(re.search(r'\((\d+)\)$', row['Device'])[1])
            if device not in windows:
                continue
            begin, duration = int(row['Start (ns)']), int(row['Duration (ns)'])
            left, right = windows[device]
            a,b = max(left, begin), min(right, begin+duration)
            if a >= b:
                continue
            spans[device, 'all'].append((a,b))
            if scope(row['Name']):
                continue
            name = row['Name']
            kind = ('NCCL' if 'nccl' in name.lower() else 'GEMM' if 'gemm' in name.lower()
                    else 'other_kernel' if row['GrdX'] else 'copy_or_other_activity')
            grid = tuple(row[k] for k in ('GrdX','GrdY','GrdZ'))
            block = tuple(row[k] for k in ('BlkX','BlkY','BlkZ'))
            resources = tuple(row[k] for k in ('Reg/Trd','StcSMem (MB)','DymSMem (MB)'))
            names[device, kind, name, grid, block, resources].append((a,b))
            categories[device, kind].append((a,b))
            spans[device, 'NCCL' if kind == 'NCCL' else 'other'].append((a,b))
    rows = []
    for previous in sorted(summary['rows'], key=lambda r:r['device']):
        device = previous['device']
        for name, key in [('all','local_GPU'),('NCCL','NCCL'),('other','unscoped_other')]:
            actual = describe(spans[device,name])
            assert actual['count'] == previous[key]['count']
            for metric in ('union_ms','summed_ms'):
                assert abs(actual[metric]-previous[key][metric]) < 1e-6
        top = sorted([dict(name=name,category=kind,grid=grid,block=block,
                          registers_per_thread=resources[0],static_shared_MB=resources[1],
                          dynamic_shared_MB=resources[2],**describe(values))
                      for (d,kind,name,grid,block,resources),values in names.items() if d == device],
                     key=lambda r:r['summed_ms'], reverse=True)
        rows.append(dict(device=device,window_ns=windows[device],
            categories={kind:describe(values) for (d,kind),values in categories.items() if d == device},
            top_unscoped=top, previous_totals_verified=True))
    result = dict(passed=True, rows=rows,
        evidence_sha256={str(p):sha(p) for p in (args.summary,args.trace,Path(__file__))},
        scope='Same measured-cycle MLP-centered windows and vendor NVTX attribution as retained summary; all counts/sums/unions must reproduce exactly. Rejected forward-only service candidate, not current-best timing. NCCL intervals include waits; totals across categories/devices are not additive critical-path savings. Exact vendor names may alias unrelated Triton functions; no semantic attribution from generic names, GPU occupancy/hardware limit, throughput, quality or MFU claim.')
    with args.output.open('x') as handle:
        handle.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True,rows=[dict(device=r['device'],categories=r['categories'],
        top10=r['top_unscoped'][:10]) for r in rows])))


if __name__ == '__main__':
    main()
