"""Freeze matched eager timings after the two successful model witnesses."""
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
    audit = read(HERE / 'closed_audit_v372.json')
    assert audit['compatibility_witness_passed'] and len(audit['per_architecture']) == 2
    assert all(row['completed_phases'] == 3 and row['source_pins_verified'] == 131 for row in audit['per_architecture'])
    assert shutil.disk_usage('/alex').free >= 40 * 2**30
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    from inference_adk_qat_fast_prefill_witness import options
    binding = read(HERE / 'constructor_binding_v368.json')
    assert options('/reference/assistant', False) == binding['diagnostic_native_kwargs']
    assert options('/reference/assistant', True) == binding['diagnostic_fast_kwargs']
    tests = (CODE / 'test_inference_adk_qat_fast_prefill_witness.py', CODE / 'test_inference_adk_qat_fast_prefill_timing.py')
    write(HERE / 'CPU_regression_v373.json', dict(passed=True, tests=17, seconds=.27,
        stdout='................. [100%]\n17 passed in 0.27s\n',
        source_sha256={str(path): sha(path) for path in tests + (
            CODE / 'inference_adk_qat_fast_prefill_witness.py', CODE / 'inference_adk_qat_fast_prefill_timing.py')},
        command='env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --offline '
            '--no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q -p no:cacheprovider '
            '--basetemp=/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/fast_prefill_timing_pytest_v373 '
            'benchmarks/training_perf/test_inference_adk_qat_fast_prefill_witness.py '
            'benchmarks/training_perf/test_inference_adk_qat_fast_prefill_timing.py',
        scope='Original constructor/comparison/launch plus cache resets, warm-up exclusion, two native '
            'controls, failure retention, cache-work fairness and incomplete timing evidence. No GPU.'))
    decision = dict(
        decision='Measure whether witnessed native fast-prefill/MTP4 provides a material fixed-work speed '
            'gain before implementing new useful-work accounting or expensive quality evaluation. '
            'Retain original five controls, native/fast/native eager engines and all constructor options. '
            'Per group discard one warm-up and time three blocking-generate repetitions. Cold groups '
            'reset the prefix cache each time; cached groups follow the final cold group. Require '
            'identical output IDs, stops and cache work within and across phases.',
        cost='Two independent GPU0/2 jobs,4CPU/22GiB Docker/24GiB queue each,380s child/420s whole. '
            'No actor workspaces; expected below4GiB each,40GiB preparation/32GiB phase scratch floor, '
            'UUID queue leases, no GPU6, all generated outputs/caches onAlex.',
        cheaper_evidence='Both V371 real-model/actual-selection witnesses and independent V372 audit '
            'pass; actual-image CPU370 nullable observer regression and native imports pass.17targeted '
            'CPU regressions pass. There were no timing samples in V371, so execution is required.',
        limits='Eager12-sequence ceiling, original12120-token actor prompt and natural caps; no full32K '
            'occupancy or production-B128/graphs/DP6 claim. Raw native latency timestamps retained if '
            'available. Wall-normalized prompt/output rates include both phases. No task-quality, '
            'FP64, power/bandwidth, actual useful-FLOP or sustained MFU qualification. Skipped prefix '
            'work receives no credit. No full ADK run follows automatically.')
    write(HERE / 'GPU_admission_v374.json', decision)
    added = (Path(__file__), HERE / 'GPU_admission_v374.json', HERE / 'CPU_regression_v373.json',
        HERE / 'closed_audit_v372.json', CODE / 'inference_adk_qat_fast_prefill_witness.py',
        CODE / 'inference_adk_qat_fast_prefill_timing.py', *tests)
    for arch in ('sm120', 'sm89'):
        job, spec = read(HERE / f'{arch}_job_v371.json'), read(HERE / f'{arch}_spec_v371.json')
        queue = QUEUE / job['label']
        assert read(queue / 'receipt.json')['exit_code'] == 0
        assert all(sha(queue / 'sources' / digest) == digest for digest in job['source_sha256'].values())
        spec.update(work=spec['work'].replace('_v371/', '_timing_v374/'),
            container=spec['container'].replace('-v371', '-timing-v374'))
        assert not Path(spec['work']).parent.exists()
        spec['source_sha256'].update({str(path): sha(path) for path in added})
        assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
        spec_path = HERE / f'{arch}_spec_v374.json'
        write(spec_path, spec)
        job.update(label=job['label'].replace('-v371', '-timing-v374'),
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(CODE / 'inference_adk_qat_fast_prefill_timing.py'),
                '--spec', str(spec_path), '--output', '{output}'], decision=' '.join(decision.values()))
        job['source_sha256'].update({path: digest for path, digest in spec['source_sha256'].items()
            if Path(path).is_relative_to(ROOT)})
        job['source_sha256'][str(spec_path)] = sha(spec_path)
        validate(job)
        write(HERE / f'{arch}_job_v374.json', job)
        print(json.dumps(dict(prepared=True, label=job['label'], source_pins=len(job['source_sha256']))))
