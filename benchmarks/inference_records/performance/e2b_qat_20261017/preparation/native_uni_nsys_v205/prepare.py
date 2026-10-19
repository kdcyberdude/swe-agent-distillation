"""Freeze a bounded loaded CUDA trace after the one-GPU transport proof passes."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'native_uni_after_firmware_v190'
PROBE = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-nsys-cuda-transport-20261018-v207/worker/completion.json'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_uni_nsys_v205')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    proof = read(PROBE)
    assert proof['passed'] and proof['exit_code'] == 0
    audit = read(PRIOR/'closed_audit.json')
    assert audit['valid_short_screen'] and audit['metrics']['observed_step_MFU_pct_lower'] < 50
    job = read(PRIOR/'job.json')
    assert all(sha(Path(path)) == digest for path, digest in job['source_sha256'].items())
    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(PRIOR/'prepared_sources', prepared)
    for name in ('nsys_python.py', 'nsys_config.json'):
        shutil.copyfile(HERE.parent/'nsys_cuda_transport_v207'/name, prepared/name)
    (prepared/'nsys_python.py').chmod(0o755)
    nsconfig = read(prepared/'nsys_config.json')
    nsconfig['flags'][nsconfig['flags'].index('--duration=1')] = '--duration=5'
    (prepared/'nsys_config.json').write_text(json.dumps(nsconfig, indent=2)+'\n')
    path = prepared/'benchmark.py'
    source = path.read_text()
    old = "'-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',"
    assert source.count(old) == 1
    source = source.replace(old, old+"\n            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',")
    path.write_text(source)
    state = RUNTIME/'compaction_state'
    state.mkdir()
    shutil.copyfile(PRIOR/'compaction_state_initial.json', state/'state.json')
    shutil.copyfile(PRIOR/'compaction_state_initial.json', HERE/'compaction_state_initial.json')
    path = prepared/'run-config.json'
    config = read(path)
    assert config['native_vllm_python'] == '/usr/bin/python3' and '--profiler-config' not in config['vllm_extra_args']
    config.update(port=20905, compaction_state_dir=str(state), native_vllm_python='/reproduction/nsys_python.py')
    config['vllm_extra_args'] += ['--profiler-config', json.dumps(dict(profiler='cuda'))]
    path.write_text(json.dumps(config, indent=2)+'\n')
    spec = read(PRIOR/'run_spec.json')
    spec.update(prepared=str(prepared), records=str(BASE/'runs_native_uni_nsys_v205'), kernel_profile=True)
    spec['prepared_sources_sha256'].update({name: sha(prepared/name) for name in ('benchmark.py', 'run-config.json', 'nsys_python.py', 'nsys_config.json')})
    spec['user_policy'] = 'Match V190 uni/nativeV2/QAT/BF16/local2D DP6/API6/B128/P8192/setup8,24CPU/188GiB Docker/208GiB queue RAM,original actors/sampling/tools,32K and exact initial16K compaction state,480s warmup+120s observation. Add only a5s process-tree CUDA/graph Nsight capture triggered by the existing start_profile timer and supervised native-process lifetime, plus the profiler read-only mount and fresh namespace/port. No Torch annotations/shapes/stacks. Actual profile timing must be read from retained clocks. Diagnostic only; no causal speedup, accuracy or sustained milestone claim.'
    write(HERE/'run_spec.json', spec)
    shutil.copytree(prepared, HERE/'prepared_sources')
    shutil.copyfile(PROBE, HERE/'transport_proof.json')
    write(HERE/'admission_decision.json', dict(reason='V193 Torch profile lowers observed MFU to15.37% versus the21.76% unprofiled screen. Its pre-API gaps cannot establish a native host bottleneck. Check those gaps with CUDA API/graph activity only before selecting optimization.',
        cost='GPUs0–5 exclusively;24CPU,188GiB Docker/208GiB queue RAM;480s warmup+120s measurement;5s CUDA capture;1800s whole-job deadline. GPU6 excluded.',
        cheaper_evidence='Completed unprofiled screen, CPU lifetime proof and the bounded one-GPU CUPTI transport proof are prerequisites. They cannot reveal launch timing under the real concurrent actor workload.',
        scope=spec['user_policy'], retention='All native attempts, partial failures and source pins retained. Raw Nsight reports/SQLite/native log remain under this run on /alex with a separate SHA manifest in the closed CPU audit.'))
    job['label'] = 'adk-e2b-qat-native-uni-nsys5-setup8-b128-w480-m120-20261018-v205'
    job['command'] = [str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_fork_run.py'), '--spec', str(HERE/'run_spec.json'), '--output', '{output}']
    paths = [Path(__file__), HERE/'run_spec.json', HERE/'admission_decision.json', HERE/'transport_proof.json', HERE/'compaction_state_initial.json', *sorted((HERE/'prepared_sources').rglob('*'))]
    job['source_sha256'].update({str(p): sha(p) for p in paths if p.is_file()})
    job['decision'] = spec['user_policy']
    write(HERE/'job.json', job)
    print(job['label'], len(job['source_sha256']))
