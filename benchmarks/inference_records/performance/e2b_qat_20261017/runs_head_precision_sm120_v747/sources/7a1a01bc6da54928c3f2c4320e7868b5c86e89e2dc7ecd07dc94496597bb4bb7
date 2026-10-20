"""Prepare the predeclared actual-input head experiment; enqueue CPU controls only."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CODE = ROOT / 'benchmarks/training_perf'
PREP = HERE / 'head_precision_operation_v747'
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/head_precision_operation_v747')
PROTOCOL = HERE / 'head_precision_actual_inputs_v740/prospective_protocol_v740.json'
sys.path.insert(0, str(CODE))
from gpu_queue import DEFAULT_QUEUE, UUIDS, enqueue, validate


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    worker = CODE / 'inference_adk_qat_head_precision_probe_v2.py'
    tests = CODE / 'test_inference_adk_qat_head_precision_v3.py'
    dependencies = [worker, tests, CODE / 'inference_adk_qat_head_precision.py',
                    CODE / 'inference_adk_qat_head_capture_worker_v2.py', Path(__file__)]
    for path in dependencies:
        ast.parse(path.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    assert not protocol['GPU_or_model_admitted']
    source_files = [Path(path) for path in protocol['native_source_sha256']]
    assert all(sha(path) == protocol['native_source_sha256'][str(path)] for path in source_files)
    PREP.mkdir()
    WORK.mkdir()
    pins = {}
    for rank, architecture in ((0, 'sm120'), (2, 'sm89')):
        prior = HERE / 'quality_divergence_probe_v736' / (architecture + '_spec.json')
        spec = json.loads(prior.read_text())
        parent = Path(spec['capture'])
        manifest = json.loads((parent / 'manifest.json').read_text())
        assert sha(parent / 'requests.jsonl') == manifest['requests_sha256']
        assert manifest['physical_rank'] == rank and manifest['GPU_UUID'] == UUIDS[rank]
        capture = WORK / ('input_' + architecture)
        capture.mkdir()
        (capture / 'requests.jsonl').write_bytes((parent / 'requests.jsonl').read_bytes())
        (capture / 'head_protocol.json').write_bytes(PROTOCOL.read_bytes())
        manifest['head_protocol_sha256'] = sha(PROTOCOL)
        write(capture / 'manifest.json', manifest)
        spec.update(capture=str(capture), work=str(WORK / ('probe_' + architecture)),
                    container='e2b-head-precision-' + architecture + '-v747')
        for path in [*dependencies, PROTOCOL, *source_files, HERE / 'fp32_head_source_v502_cache/vllm/config/model.py',
                     HERE / 'head_precision_operation_v744/withdrawn_before_GPU_v746.json', capture / 'manifest.json',
                     capture / 'requests.jsonl', capture / 'head_protocol.json']:
            spec['source_sha256'][str(path)] = sha(path)
        specpath = PREP / (architecture + '_spec.json')
        write(specpath, spec)
        for name in ('manifest.json', 'requests.jsonl', 'head_protocol.json'):
            (PREP / (architecture + '_' + name)).write_bytes((capture / name).read_bytes())
        local = {path: digest for path, digest in spec['source_sha256'].items() if Path(path).is_relative_to(ROOT)}
        local[str(specpath)] = sha(specpath)
        local[str(ROOT / 'benchmarks/gpu_setup/run.py')] = sha(ROOT / 'benchmarks/gpu_setup/run.py')
        pins.update(local)
        job = dict(label='adk-e2b-qat-head-precision-' + architecture + '-20261020-v747',
            kind='diagnostic', gpus=[rank], cpu_threads=4, worker_threads=4, max_ram_gib=24,
            timeout_seconds=420, max_gpu_memory_mib={str(rank): 24576 if rank == 0 else 18432},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--spec', str(specpath), '--output', '{output}'],
            source_sha256=local,
            decision='Only after nine CPU controls pass and source checkpoint. Original physicalGPU'
                + str(rank) + ';4CPU/24GiBqueue/22GiBDocker;420souter,380schild+20scleanup;8GiBoutput/cache. '
                'Unchanged witnessed nativeMTP2/QAT/BF16/V2/uni/async/eager/APC/P8192/B12 generation, with '
                'a target-only head observation extension. Three fixed label-blind contexts; capture-off/on/off '
                'one-token controls and one17-token native-runtime control. Replay identical actual BF16hidden '
                'rows and unchanged tied BF16weights through native BF16/FP32-output/BF16 heads, restoring dtype '
                'in finally and verifying draft scope/weight/input/matmul flags. All262144columns use FP64CPU '
                'projection and softcap references at M1/M3with predeclared2^-16maximum/2^-18RMS normalized '
                'gates, no worse than both native controls, largest16outliers and512MiBextraGPUallocation bound. '
                'After correctness only,10warm/10evicted256MiB alternating operation timings. No full-model '
                'precision change, quality, productionB128/graph/full32K, causal regression, end-to-end '
                'speed/energy or >50%MFUpromotion. Preserve every failure and actual captured tensor.')
        validate(job)
        write(PREP / (architecture + '_job.json'), job)
    cpu = dict(label='adk-e2b-qat-head-precision-CPU-20261020-v747', kind='cpu', gpus=[],
        cpu_threads=1, worker_threads=1, max_ram_gib=2, timeout_seconds=120,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(tests), '--output', '{output}'],
        source_sha256=pins,
        decision='CPU1/2GiB/120s; nine actual helper/callback/controller/AST controls. Exercise exact '
            'dtype restoration including error, fixed numerical gates/finiteness/weight fingerprints, '
            'forward-hook output identity and immediate tensor persistence, shared-processor rejection, '
            'nine-response off/on/off protocol, observer change reporting, original-error partial retention '
            'and exact witnessed model keywords except the capture subclass. Native vLLM imports and CUDA '
            'tensor guard are mocked for this CPU fixture; no model/GPU or numerical qualification. '
            'Both GPU jobs remain unsubmitted until pass and checkpoint.')
    write(PREP / 'CPU_job.json', cpu)
    (PREP / 'README.md').write_text('# Actual target-head precision operation\n\nUse the unchanged three '
        'label-blind contexts per original replica0and2 from divergence736. Nine CPU controls precede '
        'two at-most420s diagnostics,4CPU/24GiBqueue/22GiBDocker and8GiBoutput/cache each. Generation stays '
        'BF16 with nativeMTP2 and APC. Capture-off/on/off checks persist actual BF16target-head inputs '
        'and logits without replacing outputs. The target and draft processors are separately verified.\n\n'
        'After generation, replay the same operands through native BF16/FP32-output/BF16 routes, with '
        'original dtype restored. Full-vocabulary FP64projection/softcap checks, outliers, memory and '
        'bounded timing follow the immutable740protocol. No model weights are saved; checkpoint and '
        'actual tied-weight fingerprints must match. No original quality cap/floor change, model '
        'precision deployment, full32K/productionB128 equivalence or quality/MFUpromotion.\n')
    registered = enqueue(DEFAULT_QUEUE, cpu)
    write(PREP / 'CPU_registration.json', dict(registered=str(registered), GPU_jobs_submitted=False,
        protocol_sha256=sha(PROTOCOL), original_quality_gate_unchanged=True))
    print(json.dumps(dict(registered=str(registered), GPU_jobs_submitted=False, source_pins=len(pins))))
