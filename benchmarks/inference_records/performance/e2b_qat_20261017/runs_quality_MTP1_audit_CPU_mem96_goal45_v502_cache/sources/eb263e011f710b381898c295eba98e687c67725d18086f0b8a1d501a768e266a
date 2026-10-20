"""Freeze two bounded MTP2 committed-position witnesses after V242 compatibility."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
PREVIOUS = HERE.parent/'mtp_native_compat_v242'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp_committed_positions_v255')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    closed = read(PREVIOUS/'closed_audit.json')
    assert closed['compatibility_passed'] and len(closed['per_architecture']) == 2
    assert all(row['compatibility_passed'] and len(row['responses']) == 5 for row in closed['per_architecture'])
    failed = read(HERE.parent/'mtp_committed_positions_v251/closed_audit.json')
    assert not failed['committed_positions_qualified']
    assert all(row['exit_code'] == 1 and not row['timed_out'] for row in failed['per_architecture'])
    original = read(PREVIOUS/'sm120_spec.json')
    settings = read(Path(original['reference'])/'witness.json')
    assert sha(Path(original['capture'])/'prompt.json') == settings['requests_sha256']
    assistant = Path(original['reference'])/'assistant'
    for row in settings['assistant_files']:
        assert sha(assistant/row['name']) == row['sha256']
    RUNTIME.mkdir(exist_ok=False)
    write(HERE/'CPU_regression.json', dict(result='38 passed in0.52s',
        command='uv run --offline --no-project --python /usr/bin/python3 --with pytest python -B -m pytest -q '
            'benchmarks/training_perf/test_inference_adk_qat_mtp_positions_witness.py '
            'benchmarks/training_perf/test_inference_adk_qat_mtp_scheduler.py '
            'benchmarks/training_perf/test_inference_adk_qat_mtp_compatibility.py '
            'benchmarks/training_perf/test_inference_adk_qat_spec_witness.py',
        scope='Strict MTP2/V2/standard-verifier gate, unchanged legacy guards and committed arithmetic; '
            'cached/chunked/optimistic/rejected/EOS work; byte-exact active view; independent response '
            'IDs/cache/generated/canonical FLOPs. CPU fixtures do not prove actual V2 execution.'))
    contract = dict(
        decision='Qualify committed target-position accounting on actual native MTP2/V2 before using '
            'that ledger for ADK MFU. Preserve the original non-spec observer and V1/ngram guards.',
        cost='Two independent physicalGPU0/SM120 andGPU2/SM89 diagnostics, each4CPU/22GiB Docker/24GiB '
            'queue RAM and240s whole-job bound. Original five V242 cases, eager/uni/async/P8192/12seq/32K '
            'and0.65GPU-memory fraction. No network, HTTP, tools, GPU6 or full task evaluation.',
        cheaper_evidence='V242 loads and executes native BF16 assistant, QAT target, two MTP drafts and '
            'standard verification on both architectures.38 CPU regressions pass. Neither compatibility '
            'nor fixtures prove actual native async schedules/cache hits/stop-trimmed outputs reconcile.',
        qualification='Require all five unique native response IDs, actual cached/uncached prompt counts, '
            'emitted token counts, final cursor=prompt+generated-1 and per-request/aggregate canonical '
            'target FLOPs. Preserve raw128MiB preallocated ledger on artifact disk with SHA; retain '
            'byte-exact header and every nonzero step in source records. Only unused zero sentinels are '
            'excluded from the active view. Raw acceptance, rejected and drafter work cannot earn useful '
            'target FLOPs. No task-quality, graph/DP6, speed, MFU, power or bandwidth promotion.',
        prerequisite_sha256=sha(PREVIOUS/'closed_audit.json'),
        prior_failure='V251 failed before inference because native engine passes vllm_config by keyword. '
            'Preserved both raw failures. Correct only the constructor parameter name; committed arithmetic unchanged.',
        regression='Native keyword/kwargs test fails before the correction and passes after it; all38 CPU checks pass.')
    write(HERE/'prospective_contract.json', contract)
    names = ['inference_adk_qat_mtp_positions_witness.py', 'inference_adk_qat_mtp_compatibility.py',
        'inference_adk_qat_mtp_worker.py', 'inference_adk_qat_mtp_scheduler.py',
        'inference_adk_qat_spec_scheduler.py', 'inference_adk_qat_mmap_scheduler.py',
        'inference_adk_qat_scheduler.py', 'inference_adk_qat_spec_witness.py', 'inference_adk_flops.py',
        'inference_adk_qat_attention_probe.py', 'inference_adk_qat_prefill_model_witness.py',
        'inference_adk_qat_spec_compatibility.py', 'inference_adk_qat_local2d.py', 'gpu_queue.py',
        'test_inference_adk_qat_mtp_positions_witness.py', 'test_inference_adk_qat_mtp_scheduler.py',
        'test_inference_adk_qat_mtp_compatibility.py', 'test_inference_adk_qat_spec_witness.py',
        'test_inference_adk_qat_spec_scheduler.py', 'test_inference_adk_qat_mmap_scheduler.py']
    sources = [ROOT/'benchmarks/training_perf'/name for name in names]
    sources += [HERE.parent/'mtp_committed_positions_v251/closed_audit.json', Path(__file__), HERE/'CPU_regression.json', HERE/'prospective_contract.json',
        PREVIOUS/'closed_audit.json', Path(original['capture'])/'prompt.json',
        Path(original['reference'])/'witness.json',
        HERE.parent/'gemma4_mtp_assistant_v237/effective_token_ID_audit_v244.json',
        HERE.parent/'native_mtp_source_v246/config_selection_CPU_v249.json']
    pins = {str(path): sha(path) for path in sources}
    pins.update({str(assistant/row['name']): row['sha256'] for row in settings['assistant_files']})
    for gpu, arch in ((0, 'sm120'), (2, 'sm89')):
        spec = dict(gpu=gpu, model=original['model'], capture=original['capture'], reference=original['reference'],
            work=str(RUNTIME/f'work_{arch}'), container=f'gemma-qat-mtp-positions-{arch}-v255', source_sha256=pins)
        write(HERE/f'{arch}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-MTP-committed-positions-{arch}-20261018-v255', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=240,
            max_gpu_memory_mib={str(gpu): 30500 if gpu == 0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_positions_witness.py'),
                '--spec', str(HERE/f'{arch}_spec.json'), '--output', '{output}'],
            source_sha256={path: digest for path, digest in pins.items() if Path(path).is_relative_to(ROOT)},
            decision=contract['decision'])
        job['source_sha256'][str(HERE/f'{arch}_spec.json')] = sha(HERE/f'{arch}_spec.json')
        write(HERE/f'{arch}_job.json', job)
        print(job['label'])
