"""Freeze the M32 ADK screen after actual mixed-query and model witnesses."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CAMPAIGN = HERE.parents[1]
CONTROL = HERE.parent / 'native_after_firmware_v182'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_prefill_after_firmware_v183')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    proofs = []
    for arch in ('sm120', 'sm89'):
        for kind, version in [('mixed', '167'), ('native', '181')]:
            proof = CAMPAIGN / f'runs_prefill_{kind}_{arch}_v{version}/closed_audit.json'
            audit = json.loads(proof.read_text())
            if not audit['passed']:
                raise ValueError('Missing successful operation/model gate')
            if kind == 'native' and (audit['matched_cases'] != 5 or audit['actual_M32_calls'] <= 0
                                    or not all(audit['emitted_ID_and_stop_equality'])):
                raise ValueError('Native witness did not exercise M32 and preserve emitted IDs')
            proofs.append(proof)
    job = json.loads((CONTROL / 'job.json').read_text())
    if any(sha(path) != expected for path, expected in job['source_sha256'].items()):
        raise ValueError('The control source closure changed')
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME / 'prepared'
    shutil.copytree(CONTROL / 'prepared_sources', prepared)
    state = RUNTIME / 'compaction_state'; state.mkdir()
    shutil.copyfile(CONTROL / 'compaction_state_initial.json', state / 'state.json')
    shutil.copyfile(CONTROL / 'compaction_state_initial.json', HERE / 'compaction_state_initial.json')
    config_path = prepared / 'run-config.json'; config = json.loads(config_path.read_text())
    config['port'] = 20883; config['compaction_state_dir'] = str(state)
    index = config['vllm_extra_args'].index('--worker-extension-cls') + 1
    if config['vllm_extra_args'][index] != 'inference_adk_qat_local2d.Local2DWorkerExtension':
        raise ValueError('Unexpected control worker policy')
    config['vllm_extra_args'][index] = 'inference_adk_qat_prefill_worker.PrefillReuseWorkerExtension'
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    spec = json.loads((CONTROL / 'run_spec.json').read_text())
    helpers = ['inference_adk_qat_prefill_reuse.py', 'inference_adk_qat_prefill_policy.py',
               'inference_adk_qat_prefill_worker.py']
    for name in helpers:
        shutil.copyfile(ROOT / 'benchmarks/training_perf' / name, prepared / name)
        spec['prepared_sources_sha256'][name] = sha(prepared / name)
    spec['prepared'] = str(prepared)
    spec['prepared_sources_sha256']['run-config.json'] = sha(config_path)
    spec['records'] = str(CAMPAIGN / 'runs_prefill_after_firmware_v183')
    spec['user_policy'] = ('Match V182 native control: original QAT/BF16/nativeV2, DP6/API6/B128/P8192/setup8,480s warmup+120s measurement,32K adaptive compaction and original actor sampling/tools. Clone the exact initial compaction state. Change only global512/8Q/1KV BF16 prefill query tile to32/4warps when max_query>=64 through the operation/model-qualified helper. Original local2D and global decode policy remain. Fresh namespace/API port only. No profiler, extra quantization or changed quality budget. No sustained MFU/task-accuracy claim from preparation or five-call witnesses.')
    write(HERE / 'run_spec.json', spec); shutil.copytree(prepared, HERE / 'prepared_sources')
    write(HERE / 'admission_decision.json', dict(reason='Both architectures pass mixed-query FP64/full-bit comparisons and actual nativeV2 model token/stop equality with M32 exercised. Measure full ADK serving cost before any promotion.',
        cost='GPUs0–5 exclusively;24 admitted CPU/4 math threads;188GiB Docker/208GiB queue RAM;480s warmup+120s measurement;1800s whole-job bound. No GPU6.',
        controls='Same initial compaction-state bytes, inputs, sampling, cache seed and serving/task settings as V182. Dynamic task trajectories can differ; this is a bounded screen, not a causal fixed-work speedup proof.',
        expected_outputs='Useful MFU, prefill and sampled/completed generation, power/energy, DRAM/PCIe, actual contexts and all completed/partial inference records.',
        quality='Original numerical/accuracy requirements unchanged. Five-call native equality and operation FP64 checks do not qualify task accuracy; matched quality and sustained600s/all-ten-minute checks remain.'))
    job['label'] = 'adk-e2b-qat-prefill-after-firmware-setup8-b128-w480-m120-20261018-v183'
    job['command'] = [str(ROOT / 'benchmarks/.venv/bin/python'),
        str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
        '--spec', str(HERE / 'run_spec.json'), '--output', '{output}']
    paths = [Path(__file__), HERE / 'run_spec.json', HERE / 'admission_decision.json',
             HERE / 'compaction_state_initial.json', *proofs, *sorted((HERE / 'prepared_sources').rglob('*'))]
    job['source_sha256'].update({str(path): sha(path) for path in paths if path.is_file()})
    job['decision'] = spec['user_policy']
    write(HERE / 'job.json', job)
    print(job['label'], len(job['source_sha256']), 'source pins')
