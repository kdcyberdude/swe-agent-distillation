"""Prepare bounded same-context ABA probes; enqueue CPU controls only."""
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CODE = ROOT / 'benchmarks/training_perf'
PREP = HERE / 'quality_divergence_probe_v736'
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/quality_divergence_probe_v736')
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
    worker = CODE / 'inference_adk_qat_divergence_probe.py'
    tests = CODE / 'test_inference_adk_qat_divergence_probe.py'
    for path in (worker, tests):
        ast.parse(path.read_text())
    parent = HERE / 'quality_divergence_v731'
    metadata = json.loads((parent / 'inputs_manifest.json').read_text())
    requests = parent / 'requests.jsonl'
    assert sha(requests) == metadata['requests_sha256']
    rows = [json.loads(line) for line in requests.read_text().splitlines()]
    PREP.mkdir()
    WORK.mkdir()
    pins = {}
    for rank, architecture in ((0, 'sm120'), (2, 'sm89')):
        spec = json.loads((HERE / 'MTP2_M32_current_v502_cache' / (architecture + '_spec.json')).read_text())
        selected = [row for row in rows if row['rank'] == rank]
        assert len(selected) == 3 and max(len(row['prompt_token_ids']) for row in selected) >= 64
        capture = WORK / ('input_' + architecture)
        capture.mkdir()
        frozen = capture / 'requests.jsonl'
        frozen.write_text(''.join(json.dumps(row) + '\n' for row in selected))
        write(capture / 'manifest.json', dict(physical_rank=rank, GPU_UUID=UUIDS[rank],
            requests_sha256=sha(frozen), parent_requests_sha256=metadata['requests_sha256'],
            parent_inputs_manifest_sha256=sha(parent / 'inputs_manifest.json'), examples=3,
            checkpoint_sha256=selected[0]['checkpoint_sha256'], quality_or_performance_qualified=False))
        spec.update(capture=str(capture), work=str(WORK / ('probe_' + architecture)),
                    container='e2b-divergence-' + architecture + '-v736')
        for path in [worker, tests, Path(__file__), requests, parent / 'inputs_manifest.json',
                     capture / 'manifest.json', frozen]:
            spec['source_sha256'][str(path)] = sha(path)
        specpath = PREP / (architecture + '_spec.json')
        write(specpath, spec)
        for name in ('manifest.json', 'requests.jsonl'):
            (PREP / (architecture + '_' + name)).write_bytes((capture / name).read_bytes())
        local = {path: digest for path, digest in spec['source_sha256'].items() if Path(path).is_relative_to(ROOT)}
        local[str(specpath)] = sha(specpath)
        local[str(ROOT / 'benchmarks/gpu_setup/run.py')] = sha(ROOT / 'benchmarks/gpu_setup/run.py')
        pins.update(local)
        job = dict(label='adk-e2b-qat-logit-divergence-' + architecture + '-20261020-v736',
            kind='diagnostic', gpus=[rank], cpu_threads=4, worker_threads=4, max_ram_gib=24,
            timeout_seconds=420, max_gpu_memory_mib={str(rank): 24576 if rank == 0 else 18432},
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(worker), '--spec', str(specpath), '--output', '{output}'],
            source_sha256=local,
            decision='Only after six CPU regressions pass and source checkpoint. Original physicalGPU'
                + str(rank) + ';4CPU/24GiBqueue/22GiBDocker;420souter,380schild+20scleanup;8GiBoutput/cache bound. '
                'Same QAT/BF16/verified BF16assistant/standard nativeMTP2/V2/uni/async/eager/APC/P8192/B12 '
                'configuration as the independently qualified matching witness. Three label-blind shared contexts '
                'from original rank; native/M32/native ABA, serial/batch3 cold/warmAPC and logprobability '
                'observation-neutrality controls.54one-token responses plus one17-token native-runtime warm control. '
                'This finite diagnostic precedes new arithmetic or full quality runs. Original benchmark caps/floors '
                'unchanged; no regrading, score-driven retry, raw-logit/FP64 or productionB128/graph/full32K equivalence, '
                'causal whole-model quality attribution, serving or performance/MFU promotion. Preserve every partial '
                'response and native-repeat/observer failure.')
        validate(job)
        write(PREP / (architecture + '_job.json'), job)
    cpu = dict(label='adk-e2b-qat-logit-divergence-CPU-20261020-v736', kind='cpu', gpus=[],
        cpu_threads=1, worker_threads=1, max_ram_gib=2, timeout_seconds=120,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(tests), '--output', '{output}'],
        source_sha256=pins,
        decision='CPU1/2GiB/120s; six regressions of the actual ABA54-response schedule, observation changes, '
            'original-error partial evidence, finite probabilities, frozen routing/roles/policy, and exact '
            'qualified nativeMTP2LLM keyword binding. No Docker/model/GPU, arithmetic, quality or performance '
            'qualification. GPUjobs remain unsubmitted until this passes and code is checkpointed.')
    write(PREP / 'CPU_job.json', cpu)
    (PREP / 'README.md').write_text('# Next-token numerical diagnostic\n\nThree frozen label-blind shared '
        'contexts from each original physical replica0and2. One eager nativeMTP2engine per architecture '
        'uses exactly the accepted matching-witness configuration with APC on. Native/M32/native ABA phases '
        'compare serial and batch3, fresh and actually reused prefixes, including selected-token neutrality '
        'when log probabilities are requested.54one-token responses and one17-token native-runtime warm '
        'control per GPU. Sampler probabilities provide relative next-token gaps, not raw logits or FP64.\n\n'
        'Six CPU checks precede GPU admission. At most two420s single-GPU diagnostics,4CPU/24GiBqueue/22GiBDocker '
        'and8GiBoutput/cache each. Recomputing a shared prefix as prefill does not replay original cached decode '
        'or productionB128/graphs. Original benchmark caps and score floors stay fixed. Preserve native-repeat, '
        'observer and partial failures; no quality, performance/MFU, causal whole-model or serving promotion.\n')
    registered = enqueue(DEFAULT_QUEUE, cpu)
    write(PREP / 'CPU_registration.json', dict(registered=str(registered), GPU_jobs_submitted=False,
                                               original_quality_gate_unchanged=True))
    print(json.dumps(dict(registered=str(registered), GPU_jobs_submitted=False, source_pins=len(pins))))
