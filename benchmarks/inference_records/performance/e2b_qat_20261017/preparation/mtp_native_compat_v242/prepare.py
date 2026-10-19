"""Freeze bounded native MTP compatibility jobs after immutable assistant verification."""
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
DOWNLOAD = HERE.parent/'gemma4_mtp_assistant_v237'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp_native_compat_v242')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    downloaded = read(DOWNLOAD/'effective_token_ID_audit_v244.json')
    assert downloaded['completed'] and downloaded['revision'] == '2d874ef7d29f9a30599a1e4b3c1cbc9595f005df'
    assert downloaded['static_text_MTP_compatible']
    assert downloaded['compatibility']['effective_vocabulary_ID_mapping_exact']
    assert downloaded['compatibility']['redundant_target_only_annotation']['id'] == 258884
    original = read(HERE.parent/'mixed_full_inproc_v236/sm120_spec.json')
    RUNTIME.mkdir(exist_ok=False)
    inputs, reference = RUNTIME/'input', RUNTIME/'reference'
    inputs.mkdir()
    reference.mkdir()
    shutil.copyfile(Path(original['capture'])/'prompt.json', inputs/'prompt.json')
    assert 258884 not in read(inputs/'prompt.json')['prompt_token_ids']
    # The dedicated model is immutable. Hardlinks add a read-only native mount
    # without rewriting/copying190MB or changing the verified source bytes.
    assistant = reference/'assistant'
    assistant.mkdir()
    for row in downloaded['files']:
        source = Path(downloaded['directory'])/row['name']
        assert source.stat().st_size == row['bytes'] and sha(source) == row['sha256']
        os.link(source, assistant/row['name'])
    settings = read(Path(original['reference'])/'witness.json')
    settings.update(assistant_revision=downloaded['revision'], assistant_files=downloaded['files'])
    assert sha(inputs/'prompt.json') == settings['requests_sha256']
    write(reference/'witness.json', settings)
    write(HERE/'witness.json', settings)
    write(HERE/'CPU_regression.json', dict(result='9 tests passed in0.12s',
        command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q benchmarks/training_perf/test_inference_adk_qat_mtp_compatibility.py',
        scope='Require actual V2/Gemma4MTP, standard verification, successful native proposal/verification calls, original QAT/BF16, unquantizedBF16 assistant, shared embeddings and original four KV targets. No CUDA compatibility or quality proof.'))
    write(HERE/'prospective_contract.json', dict(
        decision='Check the installed native Gemma4 MTP path with the original QAT/BF16 target and verified '
            'public BF16 assistant,2 native drafts, standard verification and original local2D. '
            'The configured flag alone is insufficient: require actual V2/Gemma4Speculator plus native '
            'proposal/rejection-sampler calls and correct shared embedding/KV objects.',
        cost='Two independent physicalGPU0/SM120 orGPU2/SM89 diagnostics,4CPU/22GiB Docker/24GiB queue RAM '
            'each,240s whole-job bound. Eager,uni,12-sequence ceiling,P8192,32K and0.65GPU-memory fraction. '
            'Five emitted responses from one retained actor input; no HTTP, tools or full task evaluation.',
        cheaper_evidence='Nine CPU contract tests pass; public metadata, full vocabulary-ID equality and '
            'immutable file checks pass. Static source/config checks cannot prove QAT loading, target KV '
            'sharing, native sampling, device memory fit or actual emitted outputs.',
        qualification='Runtime compatibility only. Keep actual response IDs, caps, cache counts and raw '
            'acceptance counters. Do not equate raw accepted drafts with committed positions or useful MFU. '
            'No non-spec equality, task-quality, speed or energy qualification and no quality-margin change.',
        assistant_receipt=downloaded,
        sources=['https://ai.google.dev/gemma/docs/mtp/overview', 'https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/']))
    names = ['inference_adk_qat_mtp_compatibility.py', 'inference_adk_qat_mtp_worker.py',
        'test_inference_adk_qat_mtp_compatibility.py', 'inference_adk_qat_attention_probe.py',
        'inference_adk_qat_prefill_model_witness.py', 'inference_adk_qat_spec_compatibility.py',
        'inference_adk_qat_local2d.py', 'gpu_queue.py']
    sources = [ROOT/'benchmarks/training_perf'/name for name in names]
    sources += [Path(__file__), HERE/'CPU_regression.json', HERE/'prospective_contract.json', HERE/'witness.json',
        DOWNLOAD/'effective_token_ID_audit_v244.json', DOWNLOAD/'job_v238.json',
        HERE.parent/'native_v2_source_v216/receipt.json', HERE.parent/'native_attention_source_v222/receipt.json',
        HERE.parent/'GPU_ngram_compatibility_v86/prompt.json', inputs/'prompt.json', reference/'witness.json']
    pins = {str(path): sha(path) for path in sources}
    pins.update({str(assistant/row['name']): row['sha256'] for row in downloaded['files']})
    for gpu, arch in ((0, 'sm120'), (2, 'sm89')):
        spec = dict(gpu=gpu, model=original['model'], capture=str(inputs), reference=str(reference),
            work=str(RUNTIME/f'work_{arch}'), container=f'gemma-qat-mtp-native-{arch}-v242', source_sha256=pins)
        write(HERE/f'{arch}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-MTP-native-compat-{arch}-20261018-v242', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=240,
            max_gpu_memory_mib={str(gpu): 30500 if gpu == 0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_compatibility.py'),
                '--spec', str(HERE/f'{arch}_spec.json'), '--output', '{output}'],
            source_sha256={path: digest for path, digest in pins.items() if Path(path).is_relative_to(ROOT)},
            decision=read(HERE/'prospective_contract.json')['decision'])
        job['source_sha256'][str(HERE/f'{arch}_spec.json')] = sha(HERE/f'{arch}_spec.json')
        write(HERE/f'{arch}_job.json', job)
        print(job['label'])
