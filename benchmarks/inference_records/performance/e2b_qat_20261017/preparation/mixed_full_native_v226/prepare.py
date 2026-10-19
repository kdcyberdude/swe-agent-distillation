"""Freeze the V2 mixed-only full-capture witness after native metadata controls."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'mixed_full_native_v223'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mixed_full_native_v226')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    control = read(HERE.parent/'native_v2_graph_paths_cpu_v225/completion.json')
    assert control['passed'] and control['unchanged_uniform_dispatches'] == 128
    assert control['actual_native_mixed_cases'] == 768 and control['native_attention_path_parity_checks'] == 55296
    assert control['unchanged_large_fallbacks'] == 2
    assert control['original_piecewise_capture_objects_retained'] == 35
    failures = read(PRIOR/'closed_audit.json')
    assert not failures['passed']
    assert any(r['architecture'] == 'sm120' and not r['passed'] for r in failures['per_architecture'])
    RUNTIME.mkdir(exist_ok=False)
    original = read(PRIOR/'sm89_spec.json')
    inputs, reference = RUNTIME/'input', RUNTIME/'reference'
    inputs.mkdir(); reference.mkdir()
    shutil.copyfile(Path(original['capture'])/'prompt.json', inputs/'prompt.json')
    settings = read(Path(original['reference'])/'witness.json')
    assert sha(inputs/'prompt.json') == settings['requests_sha256']
    write(reference/'witness.json', settings)
    write(HERE/'witness.json', settings)
    write(HERE/'CPU_regression.json', dict(result='30 tests passed in0.42s',
        command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q benchmarks/training_perf/test_inference_adk_qat_graph_dispatch.py benchmarks/training_perf/test_inference_adk_qat_graph_witness.py benchmarks/training_perf/test_inference_adk_qat_mixed_full.py benchmarks/training_perf/test_inference_adk_qat_mixed_full_witness.py',
        native_metadata_control=control,
        scope='Pure CPU transparent V2 dispatch/replay observation, immutable uniform descriptor identity/priority, general padding, repeated/bad plan rejection, and strict matched-output/actual-replay guards. Checksum-pinned native AST independently exercises actual priority/padding and55296 native attention-selector checks on128uniform/768mixed/2large fallback cases. No CUDA/model execution.'))
    decision = 'V223 again changes5090 cold128 greedy token58; the other eight cases and all4090 cases match, while native controls acrossV211/217/223 match exactly. Retain that rejection. This revision retains all35 original piecewise capture descriptor objects and their native capture-before-FULL order, in addition to the unchanged19 uniform graphs and19single-query/34multi-query FULL candidates. The previous candidate removed all PW captures, which can change compiled graph initialization even when a large cold prefill dispatches outside the256-token range. This is a hypothesis tested by exact outputs, not an established cause. Record all cold/cache batch dispatches, preserve the original9case output gate and require actual native FULL replay. Compilation mode, attention paths, QAT/BF16, sampling, uni/V2/async32K/P8192/B128 and35token bins remain pinned. No performance or quality promotion before both architectures pass.'
    write(HERE/'prospective_contract.json', dict(decision=decision,
        cost='Two independent diagnostic jobs, GPU0/SM120 orGPU2/SM89 UUID only;4CPU/22GiB Docker/24GiB queue RAM each;175s/phase,380s operation,420s whole job. No network, other GPUs or serving/task actors.',
        cheaper_evidence='30CPU tests plus actual pinned-native metadata dispatch and original-capture-object checks cannot prove CUDA capture/replay, original/cached emitted IDs or model memory fit. Reuse original QAT input, existing native numerical controls and the corrected loaded profile.',
        gate='Require all nine original/cached/suffix/one-query greedy and sampled emitted-ID/stop cases identical, actual general plus unchanged uniform native replay, and original35 PW capture objects/order plus19 uniform/19single-query/34multi-query mixed FULL graph descriptors. Stop/retain any mismatch; no accuracy loss allowance. Passing this narrow witness is not task accuracy, DP6/HTTP, performance or sustained50% qualification.',
        failed_prior=failures, attention_source_receipt=read(HERE.parent/'native_attention_source_v222/receipt.json'), V2_source_receipt=read(HERE.parent/'native_v2_source_v216/receipt.json'),
        CUDA_profile_correction=read(HERE.parent/'native_uni_nsys_v205/nsys_interval_correction_v214.json')))
    names = ['inference_adk_qat_mixed_full_witness.py', 'inference_adk_qat_mixed_full_worker.py',
        'inference_adk_qat_mixed_full.py', 'test_inference_adk_qat_mixed_full.py', 'test_inference_adk_qat_mixed_full_witness.py',
        'inference_adk_qat_graph_dispatch.py', 'inference_adk_qat_graph_worker.py', 'inference_adk_qat_graph_witness.py',
        'test_inference_adk_qat_graph_dispatch.py', 'test_inference_adk_qat_graph_witness.py',
        'inference_adk_qat_prefill_model_witness.py', 'test_inference_adk_qat_prefill_model_witness.py',
        'inference_adk_qat_attention_probe.py', 'inference_adk_qat_spec_compatibility.py', 'inference_adk_qat_local2d.py', 'gpu_queue.py']
    sources = [ROOT/'benchmarks/training_perf'/name for name in names]
    sources += [Path(__file__), HERE/'CPU_regression.json', HERE/'witness.json', HERE/'prospective_contract.json',
        PRIOR/'closed_audit.json', HERE.parent/'native_v2_graph_paths_cpu_v225/completion.json',
        HERE.parent/'native_v2_graph_paths_cpu_v225/probe.py', HERE.parent/'native_v2_graph_plan_cpu_v218/probe.py', HERE.parent/'native_attention_source_v222/receipt.json', HERE.parent/'native_v2_source_v216/receipt.json',
        HERE.parent/'GPU_ngram_compatibility_v86/prompt.json', inputs/'prompt.json', reference/'witness.json']
    pins = {str(p): sha(p) for p in sources}
    for gpu, architecture in ((0, 'sm120'), (2, 'sm89')):
        spec = dict(gpu=gpu, model=original['model'], capture=str(inputs), reference=str(reference),
            work=str(RUNTIME/f'work_{architecture}'), container=f'gemma-qat-mixed-full-{architecture}-v226', source_sha256=pins)
        write(HERE/f'{architecture}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-mixed-full-native-{architecture}-20261018-v226', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            max_gpu_memory_mib={str(gpu): 30500 if gpu == 0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_mixed_full_witness.py'),
                '--spec', str(HERE/f'{architecture}_spec.json'), '--output', '{output}'],
            source_sha256={path: digest for path, digest in pins.items() if Path(path).is_relative_to(ROOT)},
            decision=decision)
        job['source_sha256'][str(HERE/f'{architecture}_spec.json')] = sha(HERE/f'{architecture}_spec.json')
        write(HERE/f'{architecture}_job.json', job)
        print(job['label'])
