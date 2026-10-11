"""Single-pass, bounded current rank5 Chrome trace attribution. No tensor imports."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

CAP = 1536 * 2**20


def merged(spans):
    out = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(b, out[-1][1]))
        else:
            out.append((a, b))
    return out


class Coverage:
    # Same union/prefix-measure method as the retained P2P trace reader.
    def __init__(self, spans):
        self.spans = merged(spans)
        self.starts = [a for a, b in self.spans]
        self.prefix = [0.]
        for a, b in self.spans:
            self.prefix.append(self.prefix[-1] + b - a)

    def at(self, t):
        i = bisect_right(self.starts, t) - 1
        return 0. if i < 0 else self.prefix[i] + min(t, self.spans[i][1]) - self.spans[i][0]

    def overlap(self, spans):
        return sum(self.at(b) - self.at(a) for a, b in merged(spans))


def group(name):
    if name.startswith('centered_gQ/'):
        return 'centered_gQ'
    if name.startswith('CURRENT/module/'):
        suffix = name.rsplit('.', 1)[-1]
        return 'module/' + (suffix if suffix in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'mlp') else 'other')
    return name


def ancestry(annotations, runtimes):
    bythread = defaultdict(list)
    for a, b, name, tid in annotations:
        bythread[tid].append((a, b, name))
    launches = defaultdict(list)
    for index, row in enumerate(runtimes):
        launches[row[3]].append((index, row))
    result = {}
    for tid, rows in launches.items():
        scopes = sorted(bythread[tid])
        active, pos = [], 0
        for index, (a, b, name, _, corr) in sorted(rows, key=lambda x: x[1][0]):
            while pos < len(scopes) and scopes[pos][0] <= a:
                active.append(scopes[pos]); pos += 1
            active = [s for s in active if s[1] >= a]
            parents = [s for s in active if s[1] >= b]
            result[index] = tuple(s[2] for s in sorted(parents, key=lambda s: s[1] - s[0]))
    return result


def family(name, cat, parents):
    low = name.lower()
    if 'nccl' in low:
        return 'NCCL_raw_gather' if 'CURRENT/all_gather_into_tensor' in parents else 'NCCL_other'
    if cat in ('gpu_memcpy', 'gpu_memset'):
        return cat
    if any(n.startswith('centered_gQ/') for n in parents):
        return 'attention_gQ'
    if any(n == 'CURRENT/represented_input_equal' for n in parents):
        return 'represented_equality'
    if any(k in low for k in ('repack', 'dequant', 'decode', 'permute_scales')):
        return 'name_indicated_repack_decode'
    if any(n in ('CURRENT/attention_forward', 'CURRENT/attention_VJP') for n in parents):
        return 'other_attention'
    if any(n.startswith('CURRENT/module/') for n in parents):
        return 'projection_MLP_forward_or_replay'
    if any(k in low for k in ('gemm', 'matmul', 'marlin', 'cutlass')):
        return 'other_named_GEMM_unresolved_source'
    return 'other_unresolved'


def sweep(rows, a, b):
    edges = []
    for x, y, fam in rows:
        x, y = max(x, a), min(y, b)
        if x < y:
            edges.extend(((x, fam, 1), (y, fam, -1)))
    active = Counter(); patterns = Counter(); last = a
    for t, fam, change in sorted(edges):
        patterns[tuple(sorted(k for k, n in active.items() if n))] += t - last
        active[fam] += change; last = t
    patterns[tuple(sorted(k for k, n in active.items() if n))] += b - last
    return {(' + '.join(k) if k else 'NO_TRACKED_GPU_ACTIVITY'): v / 1e6 for k, v in patterns.items() if v}


class HashReader:
    def __init__(self, stream):
        self.stream, self.digest, self.count = stream, hashlib.sha256(), 0

    def read(self, n=-1):
        block = self.stream.read(n)
        self.count += len(block)
        if self.count > CAP:
            raise ValueError('Trace cap')
        self.digest.update(block)
        return block


def read_trace(path):
    import ijson
    before = path.stat()
    if not 0 < before.st_size <= CAP:
        raise ValueError('Trace size')
    annotations, runtimes, gpu = [], [], []
    counts = Counter(); header = {}; metadata = []; event = None
    # kvitems streams top-level members poorly for a large traceEvents array;
    # parse + ObjectBuilder retains one event at a time and header scalars.
    with path.open('rb') as stream:
        reader = HashReader(stream)
        for prefix, kind, value in ijson.parse(reader, use_float=False):
            if prefix == 'traceEvents.item' and kind == 'start_map':
                event = ijson.ObjectBuilder()
            if event is not None:
                event.event(kind, value)
                if prefix != 'traceEvents.item' or kind != 'end_map':
                    continue
                row = event.value; event = None
                counts['events'] += 1
                cat = row.get('cat', '')
                counts[cat] += 1
                if row.get('ph') == 'M':
                    if len(metadata) < 256:
                        metadata.append(row)
                    continue
                if row.get('ph') != 'X' or cat not in ('user_annotation', 'kernel', 'gpu_memcpy', 'gpu_memset', 'cuda_runtime', 'cuda_driver', 'cuda_sync'):
                    continue
                a = float(row['ts']); b = a + float(row.get('dur', 0))
                name = sys.intern(row.get('name', '')); args = row.get('args', {})
                tid = (row.get('pid'), row.get('tid'))
                corr = args.get('correlation', args.get('correlation_id'))
                if cat == 'user_annotation':
                    annotations.append((a, b, name, tid))
                elif cat in ('cuda_runtime', 'cuda_driver', 'cuda_sync'):
                    runtimes.append((a, b, name, tid, corr))
                else:
                    gpu.append((a, b, name, cat, corr, args.get('stream'), args.get('device')))
                if len(annotations) + len(runtimes) + len(gpu) > 1800000:
                    raise ValueError('Retained event cap')
            elif '.' not in prefix and kind in ('string', 'number', 'boolean', 'null'):
                header[prefix] = value
        after = path.stat()
        if reader.count != before.st_size or any(getattr(before,k) != getattr(after,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns')):
            raise ValueError('Trace changed or incomplete read')
    return annotations, runtimes, gpu, dict(counts), header, metadata, reader.digest.hexdigest()


def analyze(annotations, runtimes, gpu):
    if not gpu:
        raise ValueError('No GPU events')
    parents = ancestry(annotations, runtimes)
    correlations = defaultdict(list)
    for i, r in enumerate(runtimes):
        if r[4] is not None:
            correlations[r[4]].append(i)
    cpu = defaultdict(list); linked = defaultdict(list); named = defaultdict(list)
    phase_spans = [(a,b,name) for a,b,name,tid in annotations if name in ('SFT/forward','SFT/backward','SFT/optimizer')]
    def labels(name, a, b):
        values = [group(name)]
        if name.startswith(('CURRENT/', 'centered_gQ/')):
            values.extend(phase + '/' + group(name) for x,y,phase in phase_spans if x <= a and b <= y)
        return values
    for a, b, name, tid in annotations:
        for label in labels(name,a,b):
            cpu[label].append((a, b))
    for a,b,name,tid,corr in runtimes:
        if any(k in name.lower() for k in ('synchronize','waitevent')):
            cpu['runtime_wait/'+name].append((a,b))
    rows = []; unresolved = Counter(); latency = defaultdict(list)
    for a, b, name, cat, corr, stream, device in gpu:
        matches = correlations.get(corr, [])
        p = parents[matches[0]] if len(matches) == 1 else ()
        if len(matches) != 1:
            unresolved['no_unique_runtime'] += 1
        if not p:
            unresolved['no_cpu_scope_ancestry'] += 1
        fam = family(name, cat, p)
        rows.append((a, b, fam)); named[name].append((a, b))
        launch = runtimes[matches[0]] if len(matches) == 1 else None
        scope_names = {scope for name in p for scope in labels(name,launch[0],launch[1])}
        for scope in scope_names:
            linked[scope].append((a, b))
            if len(matches) == 1:
                latency[scope].append(a - runtimes[matches[0]][0])
    device_index = Coverage((a, b) for a, b, *_ in gpu)
    scopes = {}
    for name, spans in cpu.items():
        union = Coverage(spans); lspans = linked[name]
        delays = sorted(latency[name])
        scopes[name] = dict(count=len(spans), cpu_duration_sum_s=sum(b-a for a,b in spans)/1e6,
            cpu_union_s=union.prefix[-1]/1e6,
            cpu_interval_no_tracked_GPU_s=(union.prefix[-1]-device_index.overlap(spans))/1e6,
            linked_GPU_event_count=len(lspans), linked_GPU_union_s=Coverage(lspans).prefix[-1]/1e6,
            linked_GPU_duration_sum_s=sum(b-a for a,b in lspans)/1e6,
            launch_start_to_GPU_start_p50_us=delays[len(delays)//2] if delays else None,
            launch_start_to_GPU_start_max_us=max(delays) if delays else None)
    bounds = (min(a for a,b,*_ in annotations+gpu), max(b for a,b,*_ in annotations+gpu))
    phases = {'full_profile_envelope': bounds}
    for phase in ('SFT/forward', 'SFT/backward', 'SFT/optimizer'):
        if phase in cpu:
            phases[phase] = (min(a for a,b in cpu[phase]), max(b for a,b in cpu[phase]))
    return dict(scope_metrics=scopes, phase_exclusive_patterns_s={k:sweep(rows,*v) for k,v in phases.items()},
        phase_bounds_trace_us=phases, attribution_unresolved=dict(unresolved),
        device_ids=sorted({str(r[6]) for r in gpu}), stream_ids=sorted({str(r[5]) for r in gpu}),
        top_kernel_duration_s=[dict(name=n, count=len(s), duration_sum_s=sum(b-a for a,b in s)/1e6,
            union_s=Coverage(s).prefix[-1]/1e6) for n,s in sorted(named.items(), key=lambda kv:sum(b-a for a,b in kv[1]), reverse=True)[:40]],
        scope_attribution='Unique runtime correlation plus full same-thread CPU containment; ambiguous/missing correlation remains unknown. Scope unions overlap.',
        interpretation='No-tracked-GPU gaps are observed upper bounds on possibly removable idle, not causal attribution or guaranteed savings. CPU waits and device costs are not additive. Async launches may outlive CPU scopes. One rank, profiler overhead included; no global performance, MFU or physical bandwidth inference.')


def selftest():
    c = Coverage([(0, 2), (1, 3), (5, 8)])
    assert c.spans == [(0,3),(5,8)] and c.overlap([(2,6)]) == 2
    assert sweep([(0,3,'A'),(2,5,'B')],0,6) == {'A':2e-6,'A + B':1e-6,'B':2e-6,'NO_TRACKED_GPU_ACTIVITY':1e-6}
    scopes = [(0,10,'SFT/backward',(1,2)),(1,4,'CURRENT/represented_input_equal',(1,2))]
    runtime = [(2,3,'cudaLaunchKernel',(1,2),2**63+7),(2,3,'cudaLaunchKernel',(1,3),4)]
    a = ancestry(scopes,runtime)
    assert a[0] == ('CURRENT/represented_input_equal','SFT/backward') and a[1] == ()
    result = analyze(scopes,runtime,[(6,8,'equal_kernel','kernel',2**63+7,7,0)])
    assert result['scope_metrics']['CURRENT/represented_input_equal']['linked_GPU_union_s'] == 2e-6
    assert result['scope_metrics']['CURRENT/represented_input_equal']['cpu_interval_no_tracked_GPU_s'] == 3e-6
    fixture = {'schemaVersion':1,'traceEvents':[
        {'ph':'X','cat':'user_annotation','name':'SFT/backward','ts':0,'dur':10,'pid':1,'tid':2},
        {'ph':'X','cat':'cuda_runtime','name':'cudaLaunchKernel','ts':2,'dur':1,'pid':1,'tid':2,'args':{'correlation':2**63+7}},
        {'ph':'X','cat':'kernel','name':'gemm','ts':6,'dur':2,'pid':0,'tid':7,'args':{'correlation':2**63+7,'device':0,'stream':7}}]}
    with tempfile.TemporaryDirectory(prefix='sft31-astra-current-trace-readout-resume-20261011-') as temp:
        path=Path(temp)/'synthetic.json'; raw=json.dumps(fixture).encode(); path.write_bytes(raw)
        ann,rt,gpu,counts,header,metadata,digest=read_trace(path)
        assert digest == hashlib.sha256(raw).hexdigest() and rt[0][4] == 2**63+7
        assert header['schemaVersion'] == 1 and counts['events'] == 3
        assert analyze(ann,rt,gpu)['attribution_unresolved'] == {}
    return dict(passed=True,checks=['overlap union','exclusive overlap conservation','same-thread ancestry','64-bit correlation','async GPU outside CPU scope','streaming parser and single-pass hash'], actual_trace_reads=0)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--trace',type=Path); p.add_argument('--output',type=Path); p.add_argument('--selftest',action='store_true')
    args = p.parse_args()
    assert os.sched_getaffinity(0) == {46}
    resource.setrlimit(resource.RLIMIT_AS,(3*2**30,)*2); signal.alarm(180)
    start = time.monotonic()
    if args.selftest:
        row = selftest()
    else:
        assert args.trace and args.output and not args.output.exists()
        ann, rt, gpu, counts, header, metadata, digest = read_trace(args.trace)
        row = analyze(ann,rt,gpu)
        row.update(trace=str(args.trace),trace_sha256=digest,trace_bytes=args.trace.stat().st_size,
            trace_read_passes=1,event_counts=counts,header=header,process_thread_metadata=metadata,
            qualification_all_held=True)
    row['resources'] = dict(cpu=46,threads=1,wall_s=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,GPU_calls=0)
    raw = json.dumps(row,indent=2,default=str,allow_nan=False)+'\n'
    assert len(raw.encode()) < 2**20
    if args.output:
        with args.output.open('x') as f:
            f.write(raw)
    print(json.dumps(row if args.selftest else {'output':str(args.output),'resources':row['resources']}))


if __name__ == '__main__':
    main()
