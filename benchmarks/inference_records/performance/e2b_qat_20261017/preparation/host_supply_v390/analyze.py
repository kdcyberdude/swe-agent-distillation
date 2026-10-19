"""Read measured host composition and supplied-load gauges from closed runs."""
import hashlib
import json
import os
from pathlib import Path
import re
import resource
from statistics import median

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(values):
    values = sorted(values)
    return dict(samples=len(values), minimum=values[0], median=median(values),
        p95=values[int(.95 * (len(values) - 1))], maximum=values[-1])


def analyze(name):
    audit_path = HERE.parent / name / 'closed_audit.json'
    closed = read(audit_path)
    root = Path(closed['run']) / 'performance'
    window = read(root / 'window.json')
    lo, hi = window['start_monotonic'] * 1e9, window['end_monotonic'] * 1e9
    hosts = []
    with (root / 'host_resources.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if lo <= row['monotonic_ns'] <= row['after_monotonic_ns'] <= hi:
                hosts.append(row)
    assert hosts
    memory = [{line.split()[0]: int(line.split()[1]) for line in row['memory_stat'].splitlines()} for row in hosts]
    fields = ('anon', 'file', 'shmem', 'kernel', 'pagetables', 'file_dirty', 'slab')
    composition = {key: describe([row[key] / 2**30 for row in memory]) for key in fields}
    gauges = {rank: {key: [] for key in ('vllm:num_requests_running', 'vllm:num_requests_waiting',
        'vllm:kv_cache_usage_perc', 'vllm:num_preemptions_total')} for rank in range(6)}
    info = {rank: set() for rank in range(6)}
    with (root / 'server_metrics.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if not lo <= row['before']['monotonic_ns'] <= row['after']['monotonic_ns'] <= hi:
                continue
            for key, value in row['metrics'].items():
                family = key.split('{')[0]
                engine = re.search(r'engine="([0-5])"', key)
                if engine and family in gauges[int(engine[1])]:
                    gauges[int(engine[1])][family].append(value)
            for line in row['raw'].splitlines():
                if not line.startswith('vllm:cache_config_info{'):
                    continue
                rank = int(re.search(r'engine="([0-5])"', line)[1])
                tokens = int(re.search(r'kv_cache_size_tokens="(\d+)"', line)[1])
                concurrency = float(re.search(r'kv_cache_max_concurrency="([\d.]+)"', line)[1])
                info[rank].add((tokens, concurrency))
    per_gpu = []
    for rank, values in gauges.items():
        assert all(values.values())
        assert all(0 <= n <= 128 for n in values['vllm:num_requests_running'])
        assert all(0 <= n <= 1 for n in values['vllm:kv_cache_usage_perc'])
        per_gpu.append(dict(rank=rank, gauge_samples={k: describe(v) for k, v in values.items()},
            observed_interior_preemption_increment=max(values['vllm:num_preemptions_total']) - min(values['vllm:num_preemptions_total']),
            native_reported_cache_info=[dict(tokens=t, max_concurrency_at32768=c) for t, c in sorted(info[rank])]))
    roles = {}
    for row in hosts:
        grouped = {}
        for process in row['serving_processes']:
            grouped[process['comm']] = grouped.get(process['comm'], 0) + process['rss_bytes'] / 2**30
        for role, value in grouped.items():
            roles.setdefault(role, []).append(value)
    inputs = (audit_path, root / 'window.json', root / 'host_resources.jsonl', root / 'server_metrics.jsonl')
    return dict(name=name, measured_seconds=window['measured_seconds'], host_samples=len(hosts),
        memory_components_GiB=composition, summed_serving_RSS_GiB={k: describe(v) for k, v in roles.items()},
        per_gpu=per_gpu, input_sha256={str(p): sha(p) for p in inputs},
        scope='Interior samples from the original120s window. Sample summaries are not time-weighted '
            'integrals. File memory includes dirty pages/shmem and is not all freely reclaimable; '
            'summed RSS double-counts shared pages. Native cache-info is reported metadata, not an '
            'independent physical-capacity measurement. No causal speedup, actor-memory attribution '
            'or safe larger-batch prediction is established.')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    reports = [analyze(name) for name in ('mtp4_M32_mem95_state15_v312', 'mtp4_M32_mem200_state14_v331')]
    with (HERE / 'report.json').open('x') as stream:
        stream.write(json.dumps(dict(source_sha256=sha(Path(__file__)), runs=reports), indent=2) + '\n')
    for report in reports:
        print(json.dumps(dict(name=report['name'], memory_median_GiB={k: v['median'] for k, v in report['memory_components_GiB'].items()},
            per_gpu=[dict(rank=r['rank'], running_median=r['gauge_samples']['vllm:num_requests_running']['median'],
                waiting_max=r['gauge_samples']['vllm:num_requests_waiting']['maximum'],
                KV_p95=r['gauge_samples']['vllm:kv_cache_usage_perc']['p95'],
                preemptions=r['observed_interior_preemption_increment']) for r in report['per_gpu']])) )
