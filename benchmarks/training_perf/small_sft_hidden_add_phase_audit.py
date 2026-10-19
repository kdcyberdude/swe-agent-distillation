"""Attribute retained full-hidden additions by their actual CUDA launch thread."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(2**20):
            digest.update(block)
    return digest.hexdigest()


if __name__=='__main__':
    summary_path = OUTPUT/'compressed_MLP_scratch_nsys_summary_v1.json'
    geometry_path = OUTPUT/'compressed_MLP_scratch_kernel_geometry_v1.json'
    summary = json.loads(summary_path.read_text())
    geometry = json.loads(geometry_path.read_text())
    assert summary['passed'] and geometry['passed']
    trace = OUTPUT/'compressed-MLP-scratch-nsys-stats-v1/report_cuda_kern_exec_trace_nvtx-name.csv'
    expected = next(v for n,v in summary['evidence_sha256'].items() if Path(n).name==trace.name)
    assert sha(trace)==expected
    frames = [f for f in summary['frames'] if f['cycle']==1]
    devices = {}
    for row in geometry['rows']:
        device = row['device']
        own = [f for f in frames if f['device']==device]
        callers = {f['TID'] for f in own if f['phase']=='forward'}
        workers = {f['TID'] for f in own if f['phase']=='backward'}
        assert len(callers)==len(workers)==1 and callers.isdisjoint(workers)
        lengths = {f['tokens'] for f in own if f['role']=='own'}
        assert len(lengths)==1
        tokens = next(iter(lengths))
        if device in (2,3,4):
            partner = {2:0,3:1,4:5}[device]
            offloaded = {f['tokens'] for f in frames if f['device']==partner and f['role']=='peer'}
            assert len(offloaded)==1
            tokens += next(iter(offloaded))
        # Installed CUDA elementwise launch: 128 threads, eight elements/thread.
        grid = ((tokens*1536+1023)//1024,1,1)
        candidates = [v for v in row['top_unscoped']
                      if 'CUDAFunctor_add<c10::BFloat16>' in v['name']
                      and tuple(int(x) for x in v['grid'])==grid]
        assert len(candidates)==1
        chosen = candidates[0]
        devices[device] = dict(window=row['window_ns'], caller=next(iter(callers)),
            worker=next(iter(workers)), grid=tuple(int(v) for v in chosen['grid']),
            tokens=tokens, expected=chosen, groups={})
    assert set(devices)==set(range(6))
    with trace.open() as stream:
        for row in csv.DictReader(stream):
            if 'CUDAFunctor_add<c10::BFloat16>' not in row['Kernel Name']:
                continue
            device = int(row['DevId'])
            group = devices[device]
            if tuple(int(v) for v in row['GridXYZ'].split())!=group['grid']:
                continue
            assert tuple(int(v) for v in row['BlockXYZ'].split())==(128,1,1)
            start, duration = int(row['Kernel Start (ns)']), int(row['Kernel Dur (ns)'])
            left, right = group['window']
            begin, end = max(start,left), min(start+duration,right)
            if begin>=end:
                continue
            thread = int(row['TID'])
            phase = ('backward_worker' if thread==group['worker'] else
                     'caller' if thread==group['caller'] else 'other_thread')
            value = group['groups'].setdefault(phase, dict(count=0, duration_ns=0))
            value['count'] += 1
            value['duration_ns'] += end-begin
    results = []
    for device, row in sorted(devices.items()):
        groups = row['groups']
        assert 'other_thread' not in groups
        count = sum(v['count'] for v in groups.values())
        total = sum(v['duration_ns'] for v in groups.values())/1e6
        assert count==row['expected']['count']
        assert abs(total-row['expected']['summed_ms'])<1e-6
        results.append(dict(device=device, tokens=row['tokens'], grid=list(row['grid']), total_count=count,
            total_ms=total, groups={k:dict(count=v['count'], milliseconds=v['duration_ns']/1e6)
                                   for k,v in groups.items()},
            caller_TID=row['caller'], backward_worker_TID=row['worker']))
    result = dict(passed=True, rows=results,
        evidence_sha256={str(p):sha(p) for p in (summary_path,geometry_path,trace)},
        scope='Existing current-best trace only. CUDA API launch TIDs distinguish caller from backward worker; selected full-hidden grid, event count and duration exactly reconcile to retained geometry. Caller group is not assumed to be forward-only. Backward activity is a local cost budget, not a critical-path or speed/MFU projection; excludes other shapes and kernels.')
    target = OUTPUT/'hidden_add_launch_phase_audit_v3.json'
    with target.open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, rows=results)), flush=True)
