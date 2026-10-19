"""Freeze independent CPU retention/numerics after the GPU387 terminal receipt."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == '__main__':
    gpu = read(HERE / 'sm120_job_v387.json')
    queue = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / gpu['label']
    receipt = read(queue / 'receipt.json')  # Both successful and failed terminals are retained.
    assert receipt['exit_code'] is not None
    assert all(sha(queue / 'sources' / digest) == digest for digest in gpu['source_sha256'].values())
    old = read(HERE.parent / 'marlin_launch_v337/closure_job_v344.json')
    pins = dict(old['source_sha256'])
    pins.update(gpu['source_sha256'])
    sources = [Path(__file__), CODE / 'inference_adk_qat_marlin_bulk_closure.py',
        HERE.parent / 'close_marlin_bulk_v388.py', HERE / 'closure_derivation_v388.json',
        HERE / 'sm120_job_v387.json', HERE / 'sm120_spec_v387.json', queue / 'receipt.json']
    pins.update({str(path): sha(path) for path in sources})
    assert all(sha(path) == digest for path, digest in pins.items())
    job = dict(label='adk-e2b-qat-marlin-bulk-closure-CPU-20261019-v388', kind='cpu', gpus=[],
        cpu_threads=1, worker_threads=1, max_ram_gib=6, timeout_seconds=420,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_marlin_bulk_closure.py'),
            '--output', '{output}'], source_sha256=pins,
        decision='Retain GPU387 terminal/partial results before independent validation. Reuse the '
            'proven image-CPU FP64 reader and original explicit RMS/rounding-floor/native-RMS '
            'formulas. Verify82GPU pins, every saved BF16 row and all timing medians; require '
            'bulk/compiled-control sample word identity and10%graph gains over both controls. '
            '1CPU/4GiB Docker/6GiB queue,420s whole; readonly repo/artifacts, network andGPU '
            'hidden. Preserve original tensor ownership/bytes and all failures. No serving or '
            'quality/MFU qualification; a slower branch stops without another geometry sweep.')
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    with (HERE / 'CPU_job_v388.json').open('x') as stream:
        stream.write(json.dumps(job, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, source_pins=len(pins))))
