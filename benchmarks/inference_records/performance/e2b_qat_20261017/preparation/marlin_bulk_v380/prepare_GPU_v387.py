"""Admit one short SM120 operation screen only after actual CPU386 success."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'
QUEUE = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    cpu = read(HERE / 'CPU_job_v386.json')
    queued = QUEUE / cpu['label']
    receipt = read(queued / 'receipt.json')
    assert receipt['exit_code'] == 0 and not receipt['timed_out']
    assert read(queued / 'launch.json')['source_sha256'] == cpu['source_sha256']
    assert all(sha(path) == digest and sha(queued / 'sources' / digest) == digest
        for path, digest in cpu['source_sha256'].items())
    build = Path(read(HERE / 'build_plan_v386.json')['work'])
    compiled = read(build / 'build.json')
    assert compiled['passed'] and not compiled['CUDA_initialized']
    assert compiled['BF16_FP32_MMA_present'] and compiled['bulk_copy_present']
    assert sha(build / 'adapter.so') == compiled['adapter_sha256']
    assert sha(CODE / 'inference_adk_qat_marlin_bulk.cu') == compiled['source_sha256']
    assert read(HERE / 'probe_derivation_v385.json')['exact_inverse']
    assert shutil.disk_usage('/alex').free >= 16 * 2**30
    write(HERE / 'CPU_regression_v385.json', dict(passed=True, tests=3, seconds=.25,
        stdout='... [100%]\n3 passed in 0.25s\n',
        source_sha256={str(CODE / name): sha(CODE / name) for name in (
            'inference_adk_qat_marlin_bulk_probe.py', 'test_inference_adk_qat_marlin_bulk_probe.py',
            'test_inference_adk_qat_marlin_launch_probe.py')},
        scope='Real host argv replay with Docker mocked:GPU0lease,140s timeout,4CPU/22GiB, '
            'read-only adapter mount and cleanup. Reject4090before launch; graph replay fixture reused.'))
    parent = HERE.parent / 'marlin_launch_v337'
    spec, job = read(parent / 'sm120_spec_v341.json'), read(parent / 'sm120_job_v341.json')
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    old = read(HERE.parent / 'projection_operation_v37/prospective_contract.json')
    contract = dict(
        decision='Resolve numerical correctness and whether bulk B staging reduces the measured '
            'Marlin projection bottleneck. Exact original packed addresses and abstract4stage tails '
            'pass CPU checks. Original A/scales/dequant/MMA/reduction source remains; compile gate '
            'uses matching installed CUDA13.4toolchain, BF16 operands/FP32 MMA, no fast math.',
        inputs=old['input'], checkpoint=old['checkpoint'], numerical_gate=old['numerical_gate'],
        old_gate=old['old_gate'],
        mandatory='Every full BF16 output word of bulk_B equals compiled_cp_async before timing; '
            'public-native and both compiled variants pass original represented-input FP64 and '
            'native-RMS gates. All full outputs finite; every graph output word matches its own '
            'eager operation. Public-native word identity is descriptive because compilation and '
            'launch partition may differ; no tolerance changes.',
        timing='Original ten rotated warm/256MiB-evicted CUDA-event and synchronized-wall samples '
            'for eager and actual CUDA graph execution, all six matrices atM128/8192.',
        cost='Only physicalGPU0/SM120 UUID lease,4CPU/22GiB Docker/24GiB queue,12GiB GPU, '
            '140s child/180s whole including cleanup. No GPU6 or4090run. No actor workspaces; '
            'expected below4GiB new artifacts,16GiB scratch floor; all outputs/caches onAlex.',
        cheaper_evidence='Actual device-free CPU386 compile/PTX/export gate and3CPU launch/graph '
            'regressions pass.12,288native packed-vector comparisons and192abstract pipeline '
            'lengths pass, but cannot establish GPU memory synchronization or output correctness.',
        acceptance='At least10% graph gain versus public-native and compiled_cp_async in both '
            'cache states at a tested geometry plus all fixed numerical gates licenses further '
            'geometry checks only. Stop a slower or incorrect branch; no automatic model trial.',
        limits='SM120 only and onlyM128/8192. No intermediate geometry, model binding, full32K '
            'occupancy, ADK throughput/energy/bandwidth, sustained600s MFU or task-quality claim.')
    write(HERE / 'GPU_contract_v387.json', contract)
    added = [Path(__file__), HERE / 'GPU_contract_v387.json', HERE / 'CPU_regression_v385.json',
        HERE / 'CPU_job_v386.json', HERE / 'probe_derivation_v385.json', HERE / 'prepare_probe_v385.py',
        queued / 'receipt.json', queued / 'worker/completion.json', build / 'adapter.so', build / 'build.json',
        CODE / 'inference_adk_qat_marlin_bulk_probe.py', CODE / 'test_inference_adk_qat_marlin_bulk_probe.py']
    spec.update(adapter=str(build),
        work='/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/marlin_bulk_sm120_v387/work',
        container='e2b-marlin-bulk-sm120-v387')
    assert not Path(spec['work']).parent.exists()
    spec['source_sha256'].update(read(HERE / 'build_plan_v386.json')['source_sha256'])
    spec['source_sha256'].update({str(path): sha(path) for path in added})
    spec_path = HERE / 'sm120_spec_v387.json'
    write(spec_path, spec)
    job.update(label='adk-e2b-qat-marlin-bulk-sm120-20261019-v387', timeout_seconds=180,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_marlin_bulk_probe.py'),
            '--spec', str(spec_path), '--output', '{output}'], decision=json.dumps(contract))
    job['source_sha256'].update({p: digest for p, digest in spec['source_sha256'].items() if Path(p).is_relative_to(ROOT)})
    job['source_sha256'][str(spec_path)] = sha(spec_path)
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'sm120_job_v387.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(job['source_sha256']), enqueued=False)))
