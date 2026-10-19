"""Admit two architecture witnesses only after the loaded CUDA timing audit."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'executor_native_v188'
PROFILE = HERE.parent/'native_uni_nsys_v205'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_graph_native_v211')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    correction = read(PROFILE/'nsys_interval_correction_v214.json')
    assert correction['passed']
    profile = read(PROFILE/'nsys_gap_readout_corrected_v214.json')
    audit = read(PROFILE/'closed_audit.json')
    native = read(HERE.parent/'native_uni_after_firmware_v190/closed_audit.json')
    fast = [r for r in profile['per_gpu'] if r['device'] in (0, 1, 5)]
    assert len(profile['per_gpu']) == 6 and len(fast) == 3
    assert audit['valid_short_screen'] and audit['source_pins_verified'] == 338
    assert audit['metrics']['observed_step_MFU_pct_lower'] >= .8*native['metrics']['observed_step_MFU_pct_lower']
    assert all(r['matched_activity_fraction'] >= .9 and r['invalid_launch_clock_pairs']/r['activity_count'] <= .001 for r in profile['per_gpu'])
    assert sum(r['submission_late_fraction_of_span'] for r in fast)/3 >= .15
    RUNTIME.mkdir(exist_ok=False)
    original = read(PRIOR/'sm89_spec.json')
    inputs, reference = RUNTIME/'input', RUNTIME/'reference'
    inputs.mkdir(); reference.mkdir()
    shutil.copyfile(Path(original['capture'])/'prompt.json', inputs/'prompt.json')
    settings = read(Path(original['reference'])/'witness.json')
    assert settings['requests_sha256'] == sha(inputs/'prompt.json')
    write(reference/'witness.json', settings)
    write(HERE/'witness.json', settings)
    write(HERE/'CPU_regression.json', dict(command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q benchmarks/training_perf/test_inference_adk_qat_graph_dispatch.py benchmarks/training_perf/test_inference_adk_qat_graph_witness.py',
        result='15 passed in0.22s', setup_failure='The benchmarks venv lacks pytest; no tests ran in that attempt. Reused cached pytest through uv offline.',
        scope='Transparent observer return/argument/exception behavior and mixed/full model-witness admission/comparison guards. No GPU, actual vLLM import or graph replay.'))
    decision = 'The audited5s native CUDA/graph trace retains meaningful pre-API gaps on5090s and acceptable joins; its120s diagnostic MFU remains within20% of the unprofiled uni screen. Native Triton declares ALWAYS graph support, but the current FULL_AND_PIECEWISE configuration captures mixed batches piecewise. Test only native FULL mode at the unchanged256-token capture ceiling and original captured bins, keeping QAT/BF16/local2D/uni/V2/async/32K/P8192 and128-sequence ceiling. Five original-input cold/cached cases plus three cached17-token suffix greedy cases per mode; suffix uses original input IDs, no previous answer/reference/verifier input. Observe actual mixed dispatch and require emitted-ID/stop equality. Native mode may select a different supported Triton path/padded shape; arithmetic identity and task accuracy are not assumed.'
    write(HERE/'prospective_contract.json', dict(decision=decision,
        cost='Two separate GPU0/SM120 and GPU2/SM89 diagnostic jobs,4CPU/22GiB Docker/24GiB queue RAM each;175s per phase,380s Docker/420s whole job. No network, other GPUs, HTTP or task actors.',
        cheaper_evidence='Reuse pinned native2D/3D numerical controls, the completed unprofiled uni screen, the current CUDA profile, static installed backend/dispatcher source and15CPU checks. These cannot establish actual full-graph dispatch, output/cache behavior or memory fit in the native model.',
        gates='Stop and retain any failed/mismatched witness. Passing eight calls does not establish task quality or authorize a sustained50% claim. Full ADK timing is a later bounded screen; no accuracy tolerance or quality gate is relaxed.',
        primary_docs='https://docs.vllm.ai/en/latest/design/cuda_graphs/',
        source_inspection=read(HERE.parent/'native_runtime_source_v210/receipt.json'),
        CUDA_profile_sha256=sha(PROFILE/'nsys_gap_readout_corrected_v214.json'),
        capture_interval_correction_sha256=sha(PROFILE/'nsys_interval_correction_v214.json'),
        closure_sha256=sha(PROFILE/'closed_audit.json')))
    names = ['inference_adk_qat_graph_witness.py', 'inference_adk_qat_graph_worker.py',
        'inference_adk_qat_graph_dispatch.py', 'test_inference_adk_qat_graph_dispatch.py',
        'test_inference_adk_qat_graph_witness.py', 'inference_adk_qat_prefill_model_witness.py',
        'test_inference_adk_qat_prefill_model_witness.py', 'inference_adk_qat_attention_probe.py',
        'inference_adk_qat_spec_compatibility.py', 'inference_adk_qat_local2d.py', 'gpu_queue.py']
    sources = [ROOT/'benchmarks/training_perf'/name for name in names]
    sources += [Path(__file__), HERE/'witness.json', HERE/'CPU_regression.json', HERE/'prospective_contract.json',
        PROFILE/'closed_audit.json', PROFILE/'nsys_gap_readout_corrected_v214.json', PROFILE/'nsys_interval_correction_v214.json',
        HERE.parent/'native_runtime_source_v210/receipt.json',
        HERE.parent/'GPU_ngram_compatibility_v86/prompt.json', inputs/'prompt.json', reference/'witness.json']
    pins = {str(p): sha(p) for p in sources}
    for gpu, architecture in ((0, 'sm120'), (2, 'sm89')):
        spec = dict(gpu=gpu, model=original['model'], capture=str(inputs), reference=str(reference),
            work=str(RUNTIME/f'work_{architecture}'), container=f'gemma-qat-graph-{architecture}-v211', source_sha256=pins)
        write(HERE/f'{architecture}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-graph-native-{architecture}-20261018-v211', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            max_gpu_memory_mib={str(gpu): 30500 if gpu == 0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_graph_witness.py'),
                '--spec', str(HERE/f'{architecture}_spec.json'), '--output', '{output}'],
            source_sha256={path: digest for path, digest in pins.items() if Path(path).is_relative_to(ROOT)},
            decision=decision)
        job['source_sha256'][str(HERE/f'{architecture}_spec.json')] = sha(HERE/f'{architecture}_spec.json')
        write(HERE/f'{architecture}_job.json', job)
        print(job['label'])
