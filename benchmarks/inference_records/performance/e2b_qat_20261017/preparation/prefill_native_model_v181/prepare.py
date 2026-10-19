"""Prepare matched native-model calls only after both mixed-query GPU gates."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CAMPAIGN = HERE.parents[1]
SCRIPTS = ROOT / 'benchmarks/training_perf'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_prefill_native_model_v181')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    proofs = []
    for arch in ('sm120', 'sm89'):
        proof = CAMPAIGN / f'runs_prefill_mixed_{arch}_v167/closed_audit.json'
        audit = json.loads(proof.read_text())
        if not audit['passed'] or audit['cases'] != 2:
            raise ValueError('Both mixed-query architecture gates must pass')
        proofs.append(proof)
    prompt = HERE.parent / 'GPU_ngram_compatibility_v86/prompt.json'
    original = json.loads((prompt.parent / 'spec.json').read_text())
    if sha(prompt) != original['requests_sha256']:
        raise ValueError('Original actor input changed')
    imported = HERE.parent / 'resume_after_firmware_v180/native_worker_import_v2.json'
    if json.loads(imported.read_text())['exit_code'] != 0:
        raise ValueError('Actual native worker import must pass first')
    RUNTIME.mkdir(exist_ok=False)
    capture, reference = RUNTIME / 'input', RUNTIME / 'reference'
    capture.mkdir(); reference.mkdir()
    shutil.copyfile(prompt, capture / 'prompt.json')
    settings = dict(requests_file='prompt.json', requests_sha256=sha(prompt),
                    input_source=str(prompt), input_policy='Original actor prompt IDs only; no previous output or verifier data.')
    write(reference / 'witness.json', settings)
    write(HERE / 'witness.json', settings)
    contract = dict(reason='Mixed-query operation checks cannot prove the native worker is exercised correctly in a graph-enabled model.',
        cases='Four cold greedy calls capped128/1/2/17 tokens and one cached temperature0.2/top_p0.95 call capped128, seed42, per control/candidate phase.',
        gate='Same engine and original QAT weights; prefix caches reset per phase. Require selected M32 calls only in candidate phase, matched emitted token IDs/stop reasons, cold/cache coverage and native V2/async/graph configuration.',
        cost='One job per architecture, explicitGPU0 orGPU2 UUID,4 CPU threads,22GiB Docker/24GiB queue RAM,380s operation plus cleanup<=420s. No network.',
        scope='Native model execution/equality witness only. No HTTP/DP6, tool/compaction/task accuracy, throughput, power or MFU qualification.')
    write(HERE / 'prospective_contract.json', contract)
    names = ['inference_adk_qat_prefill_model_witness.py', 'inference_adk_qat_prefill_worker.py',
             'inference_adk_qat_prefill_policy.py', 'inference_adk_qat_prefill_reuse.py',
             'inference_adk_qat_local2d.py', 'inference_adk_qat_spec_compatibility.py',
             'inference_adk_qat_attention_probe.py', 'gpu_queue.py',
             'test_inference_adk_qat_prefill_model_witness.py', 'test_inference_adk_qat_prefill_policy.py']
    paths = [SCRIPTS / name for name in names] + proofs + [Path(__file__), prompt,
        prompt.parent / 'selection_receipt.json', imported, HERE / 'witness.json',
        HERE / 'prospective_contract.json', HERE.parent / 'prefill_native_integration_CPU_v169/regression.json']
    pins = {str(path): sha(path) for path in paths}
    for arch, gpu in [('sm120', 0), ('sm89', 2)]:
        spec = dict(gpu=gpu, model=original['model'], capture=str(capture), reference=str(reference),
                    work=str(RUNTIME / ('work_' + arch)), container='gemma-qat-prefill-native-' + arch + '-v181',
                    source_sha256={**pins, str(reference / 'witness.json'): sha(reference / 'witness.json'),
                                   str(capture / 'prompt.json'): sha(capture / 'prompt.json')})
        spec_path = HERE / (arch + '_spec.json'); write(spec_path, spec)
        job = dict(label='adk-e2b-qat-prefill-native-' + arch + '-20261018-v181', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=420,
            command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(SCRIPTS / names[0]),
                     '--spec', str(spec_path), '--output', '{output}'],
            source_sha256={**pins, str(spec_path): sha(spec_path)}, decision=contract['reason'] + ' ' + contract['cost'] + ' ' + contract['scope'])
        write(HERE / (arch + '_job.json'), job)
        print(job['label'], flush=True)
