"""Bounded CPU streaming attribution of the retained rank2 profile."""
import collections
import hashlib
import json
import os
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-native-packed-backward-resume-20261008-'
resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
assert os.sched_getaffinity(0) == {47}
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
start = time.monotonic()
prior = json.loads((HERE / 'sft31-packed-gpu-retention-timeout-audit-resume-20261008-profiled-trace-evidence-v1.json').read_text())
trace = prior['arms']['retain']
path = Path(trace['path'])
assert path.stat().st_size == trace['bytes']
ranges = [r for r in trace['SFT_ranges'] if r['cat'] == 'user_annotation']


def events(stream):
    data = stream.read(1024 * 1024)
    marker = '"traceEvents"'
    pos = data.index('[', data.index(marker)) + 1
    decoder = json.JSONDecoder()
    while True:
        while pos < len(data) and data[pos] in ' \r\n\t,':
            pos += 1
        if pos == len(data):
            data = stream.read(1024 * 1024)
            pos = 0
            assert data, 'Truncated trace'
            continue
        if data[pos] == ']':
            return
        try:
            value, pos = decoder.raw_decode(data, pos)
        except json.JSONDecodeError:
            data = data[pos:] + stream.read(1024 * 1024)
            pos = 0
            assert len(data) <= 4 * 1024 * 1024, 'Bounded event decoder'
            continue
        yield value
        if pos > 1024 * 1024:
            data = data[pos:]
            pos = 0


def phase(value):
    stamp = value.get('ts', -1)
    for r in ranges:
        if r['ts'] <= stamp < r['ts'] + r['dur']:
            return r['name']
    return 'outside_SFT_ranges'


def add(table, key, event):
    item = table.setdefault(key, {'count': 0, 'inclusive_duration_sum_us': 0.})
    item['count'] += 1
    item['inclusive_duration_sum_us'] += event.get('dur', 0.)
    if 'bytes' in event.get('args', {}):
        item['bytes'] = item.get('bytes', 0) + event['args']['bytes']


kernels, cpu, copies, shapes = {}, {}, {}, {}
annotations = collections.Counter()
count = 0
with path.open() as stream:
    for event in events(stream):
        count += 1
        cat, name = event.get('cat', ''), event.get('name', '')
        where = phase(event)
        if cat == 'kernel':
            add(kernels, (where, name), event)
        elif cat == 'gpu_memcpy':
            add(copies, (where, name), event)
        elif cat == 'cpu_op':
            add(cpu, (where, name), event)
            if name in ('aten::mm', 'aten::matmul', 'aten::cat', 'aten::contiguous', 'vllm::gptq_marlin_repack'):
                dims = json.dumps(event.get('args', {}).get('Input Dims', []), separators=(',', ':'))
                add(shapes, (where, name, dims), event)
        elif cat == 'user_annotation':
            annotations[name] += 1
        if count % 8192 == 0:
            assert time.monotonic() - start < 105, '105s bounded CPU attribution'
            rss = int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmRSS:'))) * 1024
            assert rss <= 300 * 1024**2, '300MiB actual RSS bound'


def rows(table, limit=None):
    values = sorted(table.items(), key=lambda x: x[1]['inclusive_duration_sum_us'], reverse=True)
    if limit is not None:
        values = values[:limit]
    return [{'identity': list(key), **v} for key, v in values]


with path.open('rb') as stream:
    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
assert digest == trace['sha256'] and count == trace['events']
result = {'schema': 'sft31_retained_rank2_component_attribution_v1', 'status': 'ACTUAL_RETAIN_V5_TRACE_STREAMED',
          'trace': trace | {'categories': None, 'GPU_kernel_families': None, 'CUDA_copy_events': None, 'CUDA_copy_field_examples': None},
          'event_count': count, 'kernel_top40': rows(kernels, 40), 'CPU_operator_top40': rows(cpu, 40),
          'CUDA_copies_by_phase': rows(copies), 'selected_operator_shape_groups': rows(shapes),
          'user_annotations': annotations.most_common(40),
          'limits': 'Inclusive CPU operator sums overlap parents/children and CUDA duration sums can overlap streams. Neither is exposed critical-path time. Only existing measured rank2 profile; no GPU call or repeated operation proof.',
          'resources': {'CPU': 47, 'math_threads': 1, 'AS_cap_bytes': 1024**3, 'RSS_cap_bytes': 300 * 1024**2,
                        'actual_VmHWM_bytes': int(next(l.split()[1] for l in Path('/proc/self/status').read_text().splitlines() if l.startswith('VmHWM:'))) * 1024,
                        'seconds': time.monotonic() - start, 'framework_imports': 0, 'GPU_calls': 0},
          'source_sha256': {str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
output = HERE / (PREFIX + 'trace-components-result-v1.json')
with output.open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({'result': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
                  'status': result['status'], 'resources': result['resources']}))
