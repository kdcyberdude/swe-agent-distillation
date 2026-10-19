"""CPU-only current-profile row-balance estimate; no scheduling or MFU claim."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

from small_sft_async_peer_forward_nsys_summary import scope
from small_sft_head_pair_timeline import union


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,required=True)
    args = parser.parse_args()
    output = args.artifacts
    summary_path = output/'compressible_current_nsys_summary_v1.json'
    summary = json.loads(summary_path.read_text())
    assert summary['passed'] and len(summary['rows']) == 6
    trace = output/'compressible-current-nsys-stats-v1/report_cuda_gpu_trace_nvtx-name.csv'
    expected = {Path(p).name:h for p,h in summary['evidence_sha256'].items()}
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == expected[trace.name]
    windows = {}
    tokens = {}
    for device in range(6):
        frames = [f for f in summary['frames'] if f['device'] == device and f['cycle'] == 1]
        windows[device] = min(f['projected_ns'][0] for f in frames),max(f['projected_ns'][1] for f in frames)
        own = {f['tokens'] for f in frames if f['role'] == 'own'}
        assert len(own) == 1
        tokens[device] = own.pop()
    all_ops,mlp = defaultdict(list),defaultdict(list)
    with trace.open() as stream:
        for row in csv.DictReader(stream):
            device = int(re.search(r'\((\d+)\)$',row['Device'])[1])
            if device not in windows or 'nccl' in row['Name'].lower():
                continue
            left,right = windows[device]
            start = int(row['Start (ns)']);end = start+int(row['Duration (ns)'])
            span = max(left,start),min(right,end)
            if span[0] >= span[1]:
                continue
            all_ops[device].append(span)
            parsed = scope(row['Name'])
            if parsed:
                mlp[device].append(span)
    rows = {}
    for device in range(6):
        profile = output/f'compressible-current-nsys-v1/rank{device}.runner-complete.json'
        peer = json.loads(profile.read_text())['mlp_replay']['peer']
        assert peer['rows'] == 12288
        own_tokens = tokens[device]
        source = device in (2,3,4)
        model_tokens = own_tokens+12288 if source else own_tokens
        served_tokens = own_tokens if source else own_tokens+12288
        total,service = union(all_ops[device])/1e6,union(mlp[device])/1e6
        assert 0 < service < total
        rows[device] = dict(model_tokens=model_tokens,served_MLP_tokens=served_tokens,
            compute_union_ms=total,MLP_union_ms=service,other_exclusive_ms=total-service,
            observed_MLP_ms_per_row=service/served_tokens)
    pairs = []
    for receiver,source in ((0,2),(1,3),(5,4)):
        a,b = rows[source],rows[receiver]
        sa,rb = a['observed_MLP_ms_per_row'],b['observed_MLP_ms_per_row']
        optimal = (a['other_exclusive_ms']-b['other_exclusive_ms']
                   +sa*a['model_tokens']-rb*b['model_tokens'])/(sa+rb)
        pairs.append(dict(receiver=receiver,source=source,linear_balance_rows=optimal))
    modeled = []
    for transfer in range(8192,16385,1024):
        costs = {str(d):r['other_exclusive_ms']+r['observed_MLP_ms_per_row']*(
            r['model_tokens']-transfer if d in (2,3,4) else r['model_tokens']+transfer)
            for d,r in rows.items()}
        modeled.append(dict(rows=transfer,critical_compute_ms=max(costs.values()),devices=costs))
    selected = min(modeled,key=lambda r:r['critical_compute_ms'])
    original = next(r for r in modeled if r['rows'] == 12288)
    delta = selected['rows']-12288
    memory = {}
    for receiver in (0,1,5):
        data = json.loads((output/f'compressible-current-nsys-v1/rank{receiver}.compressed-attention.json').read_text())
        extra = max(delta,0)*(15*12480+(35+2)*1536*2+(4*12288+4*1536)*2)
        memory[receiver] = dict(measured_combined_peak_bytes=data['combined_reserved_peak_upper_bytes'],
            conservative_extra_storage_estimate_bytes=extra,
            projected_peak_bytes=data['combined_reserved_peak_upper_bytes']+extra,
            cap_bytes=data['allocation_cap_bytes'])
    report = dict(passed=True,devices=rows,pairs=pairs,modeled=modeled,selected=selected,
        model_compute_reduction_ms=original['critical_compute_ms']-selected['critical_compute_ms'],
        memory_estimates=memory,evidence_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (summary_path,trace,Path(__file__))},
        scope='Current-best same-recipe local non-NCCL unions; MLP includes every width/call (cache first_module_only=False). Sourcewide8192/narrow2048 andreceiver16384 chunks are unchanged. Linear per-row service model assumes fixedotherwork andignorescommunication/order/cache/shape/nonlinearallocation effects. Modeled points are CPU arithmetic, not GPU sweeps. This can justify ONE bounded uniform-row candidate, not an end-to-end gain, memory admission, cross-device causal clock, hardware limit orMFU. Original full-model FP32/cache/state/combined30-23GiB and fresh complete-update cost/quality/sustained gates remain required.')
    with (output/'row_balance_bound_v1.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,pairs=pairs,selected=selected,
        model_compute_reduction_ms=report['model_compute_reduction_ms'],memory_estimates=memory)))
