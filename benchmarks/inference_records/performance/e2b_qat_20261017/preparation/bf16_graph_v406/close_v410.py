"""Retain the closed graph probe and independently derive its fixed timing decision."""
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    manifest = read(HERE / 'sm120_job_v409.json')
    spec = read(HERE / 'sm120_spec_v409.json')
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / manifest['label']
    receipt = read(queue / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert read(queue / 'job.json') == manifest
    assert all(sha(Path(p)) == h and sha(queue / 'sources' / h) == h for p, h in manifest['source_sha256'].items())
    record = BASE / 'runs_BF16_graph_sm120_v409'
    record.mkdir()
    copied = []
    for source in sorted(queue.rglob('*')):
        if source.is_file():
            target = record / source.relative_to(queue)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied.append(dict(path=str(target), sha256=sha(target), bytes=target.stat().st_size))
    work = Path(spec['work'])
    results = work / 'results'
    for source in [work / 'device_identity.json', *results.glob('*.json'), *results.glob('*.jsonl')]:
        target = record / 'results' / source.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(source, target)
        copied.append(dict(path=str(target), sha256=sha(target), bytes=target.stat().st_size))
    result = read(results / 'results.json')
    rows = [json.loads(line) for line in (results / 'cases.jsonl').read_text().splitlines()]
    assert rows == result['cases'] and result['passed'] and len(rows) == 30
    assert all(r['native_passed'] and r['passed'] and r['all_graph_output_words_match_eager']
        and all(r['all_outputs_finite'].values()) for r in rows)
    actual = []
    for row in rows:
        ratios = {}
        for state in ('warm', 'evicted_256MiB'):
            for provider in ('native', 'bf16_cache'):
                values = row['timings'][provider][state]
                assert len(values) == 10 and all(math.isfinite(v['GPU_ms']) and v['GPU_ms'] > 0 for v in values)
            ratios[state] = statistics.median(v['GPU_ms'] for v in row['timings']['native'][state]) / statistics.median(
                v['GPU_ms'] for v in row['timings']['bf16_cache'][state])
            assert ratios[state] == row['median_native_over_candidate'][state]
        actual.append(dict(name=row['name'], rows=row['rows'], speedup=ratios,
            cache_bytes=row['cache_bytes'], qualified_gain=min(ratios.values()) >= 1.20))
    for count in (128, 320, 512, 640, 8192):
        assert len([r for r in actual if r['rows'] == count]) == 6
    shortlisted_counts = [count for count in (320, 512, 640)
        if sum(r['qualified_gain'] for r in actual if r['rows'] == count) >= 2]
    # This branch is closed before any model implementation or second-card job.
    assert not shortlisted_counts
    sample = results / 'sampled_outputs.safetensors'
    code = '''from pathlib import Path
import hashlib,json,struct
p=Path('/results/sampled_outputs.safetensors')
with p.open('rb') as f:
 n=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(n))
with p.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
assert len(header)==60 and all(v['dtype']=='BF16' and v['shape'][0]==64 for v in header.values())
print(json.dumps(dict(sha256=digest,bytes=p.stat().st_size,tensors=len(header),all_BF16=True)))
'''
    command = ['docker', 'run', '--rm', '--pull=never', '--runtime=runc', '--network=none',
        '--read-only', '--cap-drop=ALL', '--cpus=1', '--memory=128m', '--pids-limit=32',
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '--mount', f'type=bind,src={results},dst=/results,readonly', '--entrypoint=/usr/bin/python3',
        'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399', '-c', code]
    tensor = json.loads(subprocess.check_output(command, text=True, timeout=30))
    assert tensor['sha256'] == result['sampled_outputs_sha256']
    report = dict(passed=True, receipt=receipt, source_pins_verified=len(manifest['source_sha256']),
        copied=copied, timing_cases=actual, independently_recomputed_ratios=60,
        worker_reported_numerical_and_graph_cases=30,
        raw_tensor=dict(path=str(sample), **tensor), max_reserved_GiB=result['max_reserved_GiB'],
        shortlisted_counts=shortlisted_counts, decision='Reject this cache path. No4090or full-model successor.',
        source_sha256=sha(Path(__file__)), scope='All source/log/metadata evidence retained. Independent '
        'timing/header/hash audit only; FP64 gates remain worker-reported, with their full errors and '
        'sampled bytes retained. No further numerical rederivation is needed for this rejected candidate. '
        'Raw tensors remain intact on Alex. No whole-model, ADK,32K occupancy, quality or MFU claim.')
    write(HERE / 'closed_audit_v410.json', report)
    print(json.dumps(dict(passed=True, source_pins=report['source_pins_verified'],
        ratios=60, worker_numerical_cases=30, shortlisted_counts=shortlisted_counts,
        raw_tensor_bytes=tensor['bytes'], decision=report['decision'])))
