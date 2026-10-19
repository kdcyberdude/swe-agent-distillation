"""Freeze the bounded, GPU-hidden compile gate after the packed-copy CPU proof."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == '__main__':
    derivation = json.loads((HERE / 'derivation.json').read_text())
    assert derivation['passed'] and derivation['exact_inverse']
    assert len(derivation['native_copy_geometry']) == 24 and len(derivation['pipeline']) == 192
    headers = Path(derivation['headers'])
    assert sha(headers / 'marlin_bulk_template.h') == derivation['derived_sha256']
    (HERE / 'marlin_bulk_template.h').write_bytes((headers / 'marlin_bulk_template.h').read_bytes())
    sources = [CODE / name for name in ('inference_adk_qat_marlin_bulk.py',
        'inference_adk_qat_marlin_bulk.cu', 'inference_adk_qat_marlin_launch.py')]
    sources += [Path(__file__), HERE / 'prepare.py', HERE / 'transport.patch', HERE / 'derivation.json',
        HERE / 'marlin_bulk_template.h', HERE.parent / 'marlin_tma_source_v379/receipt.json']
    sources += list((HERE.parent / 'marlin_tma_source_v379').glob('*.h'))
    sources += list((HERE.parent / 'marlin_tma_source_v379').glob('*.cuh'))
    sources += list(headers.rglob('*'))
    sources = [p for p in sources if p.is_file()]
    plan = dict(headers=str(headers),
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/marlin_bulk_build_CPU_v381',
        source_sha256={str(p): sha(p) for p in sources})
    plan_path = HERE / 'build_plan_v381.json'
    with plan_path.open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    job = dict(label='adk-e2b-qat-marlin-bulk-build-CPU-20261019-v381', kind='cpu', gpus=[],
        cpu_threads=1, worker_threads=1, max_ram_gib=9, timeout_seconds=300,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_marlin_bulk.py'),
            '--plan', str(plan_path), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in sources + [plan_path] if p.is_relative_to(ROOT)},
        decision='Compile only two original-arithmetic SM120 Marlin specializations: original cp.async '
            'B staging and four row-wise bulk copies. CPU proofs cover every512packed-vector address '
            'at24original boundary slices and192pipeline lengths.1CPU/8GiB Docker/9GiB queue,300s whole; '
            'GPU hidden, no weights/reference tensors/network. Require BF16/FP32 PTX and bulk-copy '
            'instructions; no fast math. Preserve failures and all compiler outputs. No GPU/numerical '
            'or performance qualification and no automatic full-serving run.')
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    with (HERE / 'CPU_job_v381.json').open('x') as stream:
        stream.write(json.dumps(job, indent=2) + '\n')
    print(json.dumps(dict(prepared=True, source_pins=len(job['source_sha256']), enqueued=False)))
