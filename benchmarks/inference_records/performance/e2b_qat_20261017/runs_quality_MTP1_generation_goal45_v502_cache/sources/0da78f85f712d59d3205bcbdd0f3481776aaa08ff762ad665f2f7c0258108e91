"""Freeze a fresh V165 control after the authorized SSD firmware update."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
ORIGINAL = HERE.parent / 'native_mmap_local2d_setup8_b128_w480_m120_v165'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_after_firmware_v182')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    job = json.loads((ORIGINAL / 'job.json').read_text())
    if any(sha(path) != expected for path, expected in job['source_sha256'].items()):
        raise ValueError('An original control source pin changed')
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME / 'prepared'
    shutil.copytree(ORIGINAL / 'prepared_sources', prepared)
    config_path = prepared / 'run-config.json'
    config = json.loads(config_path.read_text())
    state_source = Path(config['compaction_state_dir']) / 'state.json'
    state = RUNTIME / 'compaction_state'; state.mkdir()
    if not state_source.is_file():
        raise ValueError('Missing learned control compaction state')
    shutil.copy2(state_source, state / 'state.json')
    shutil.copy2(state_source, HERE / 'compaction_state_initial.json')
    config['compaction_state_dir'] = str(state)
    config['port'] = 20882
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    spec = json.loads((ORIGINAL / 'run_spec.json').read_text())
    spec['prepared'] = str(prepared)
    spec['records'] = str(HERE.parents[1] / 'runs_native_after_firmware_v182')
    spec['prepared_sources_sha256']['run-config.json'] = sha(config_path)
    spec['user_policy'] = ('Fresh post-firmware control: original V165 native V2, non-speculative QAT/BF16, DP6/API6/B128/P8192/setup8/local2D, 32K adaptive compaction, actor sampling/tools and480s warmup+120s measurement. Only fresh prepared/output/compaction-state paths and API port change. User authorized continued code/testing without physical voltage/cooling checks. No extra diagnostic temperature/voltage abort is introduced; native hardware protections and queue resource/deadline limits remain. Preserve all partial attempts/failures. No performance or quality success is assumed.')
    write(HERE / 'run_spec.json', spec)
    shutil.copytree(prepared, HERE / 'prepared_sources')
    write(HERE / 'admission_decision.json', dict(
        reason='The previous V165 control ended in an SSD outage and the guarded replay stopped before measurement. A fresh actual ADK control is required before an M32 serving comparison.',
        cost='GPUs0–5 exclusively;24 admitted CPU threads/4 math threads;188GiB Docker/208GiB queue RAM;480s warmup+120s measured;1800s whole-job deadline. No GPU6.',
        cheaper_evidence='Mixed-query FP64 and native-model equality witnesses pass, but they omit DP6/HTTP, task setup, tools, compaction, real serving waits and same-window hardware metrics.',
        expected_outputs='Useful MFU bounds, prefill/sampled/completed generation, board power/energy, DRAM/PCIe coverage, actual contexts and complete/partial inference evidence.',
        source_pins_reused=len(job['source_sha256']), source_code_changed=False,
        qualification='Bounded120s control only; no sustained600s/all-ten-minute or accuracy qualification.'))
    job['label'] = 'adk-e2b-qat-native-after-firmware-setup8-b128-w480-m120-20261018-v182'
    job['command'] = [str(ROOT / 'benchmarks/.venv/bin/python'),
        str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
        '--spec', str(HERE / 'run_spec.json'), '--output', '{output}']
    added = [Path(__file__), HERE / 'run_spec.json', HERE / 'compaction_state_initial.json',
             HERE / 'admission_decision.json', *sorted((HERE / 'prepared_sources').rglob('*'))]
    job['source_sha256'].update({str(path): sha(path) for path in added if path.is_file()})
    job['decision'] = 'Fresh original V165 control after target SSD8B2 update and explicit user authorization to continue testing. ' + spec['user_policy']
    write(HERE / 'job.json', job)
    print(job['label'], len(job['source_sha256']), 'source pins')
