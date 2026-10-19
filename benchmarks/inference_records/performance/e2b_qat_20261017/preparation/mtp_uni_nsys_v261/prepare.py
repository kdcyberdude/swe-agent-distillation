"""Prepare a bounded native-MTP CUDA diagnostic after its unprofiled audit passes."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = HERE.parents[5]
PRIOR = HERE.parent/'mtp_uni_w480_m120_v253'
PROFILE = HERE.parent/'native_uni_nsys_v205'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_mtp_uni_nsys_v261')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    audit = read(PRIOR/'closed_audit.json')
    assert audit['valid_short_screen'] and not audit['sustained_600seconds']
    assert audit['native_speculation_counter_evidence']['all_six_ranks_exercised']
    assert 0 < audit['metrics']['observed_step_MFU_pct_lower'] < 50
    assert read(PRIOR/'per_gpu_work_v260.json')['passed']
    old_profile = read(PROFILE/'closed_audit.json')
    assert old_profile['valid_short_screen'] and old_profile['hardware_artifacts_verified'] == 21
    job = read(PRIOR/'job.json')
    assert all(sha(Path(path)) == digest for path, digest in job['source_sha256'].items())
    profile_job = read(PROFILE/'job.json')
    for name in ('nsys_python.py', 'nsys_config.json'):
        path = PROFILE/'prepared_sources'/name
        assert sha(path) == profile_job['source_sha256'][str(path)]

    RUNTIME.mkdir(exist_ok=False)
    prepared = RUNTIME/'prepared'
    shutil.copytree(PRIOR/'prepared_sources', prepared)
    for name in ('nsys_python.py', 'nsys_config.json'):
        shutil.copyfile(PROFILE/'prepared_sources'/name, prepared/name)
    (prepared/'nsys_python.py').chmod(0o755)
    assert '--duration=5' in read(prepared/'nsys_config.json')['flags']
    path = prepared/'benchmark.py'
    source = path.read_text()
    old = "'-v', f'{prepared}:/reproduction:ro', '-v', f'{directory}:/kaggle/working',"
    extra = "\n            '-v', '/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2:/nsys:ro',"
    assert source.count(old) == 1 and '/nsys:ro' not in source
    patched = source.replace(old, old+extra)
    assert patched.replace(old+extra, old) == source
    compile(patched, str(path), 'exec')
    path.write_text(patched)
    state = RUNTIME/'compaction_state'
    state.mkdir()
    for target in (state/'state.json', HERE/'compaction_state_initial.json'):
        shutil.copyfile(PRIOR/'compaction_state_initial.json', target)
        assert sha(target) == sha(PRIOR/'compaction_state_initial.json')
    path = prepared/'run-config.json'
    config = read(path)
    original = read(PRIOR/'prepared_sources/run-config.json')
    assert config['native_vllm_python'] == '/usr/bin/python3'
    assert '--profiler-config' not in config['vllm_extra_args']
    config.update(port=20961, compaction_state_dir=str(state), native_vllm_python='/reproduction/nsys_python.py')
    config['vllm_extra_args'] += ['--profiler-config', json.dumps(dict(profiler='cuda'))]
    restored = dict(config, port=original['port'], compaction_state_dir=original['compaction_state_dir'],
        native_vllm_python=original['native_vllm_python'], vllm_extra_args=config['vllm_extra_args'][:-2])
    assert restored == original
    path.write_text(json.dumps(config, indent=2)+'\n')
    spec = read(PRIOR/'run_spec.json')
    spec.update(prepared=str(prepared), records=str(BASE/'runs_mtp_uni_nsys_v261'), kernel_profile=True)
    spec['prepared_sources_sha256'].update({name: sha(prepared/name)
        for name in ('benchmark.py', 'run-config.json', 'nsys_python.py', 'nsys_config.json')})
    spec['user_policy'] = ('Match the audited V253 native MTP2/standard/QAT/BF16/local2D/uni/V2/async '
        'DP6/API6/B128/P8192/setup8 policy, original actor sampling/tools,32K ceiling and exact initial16K '
        'compaction bytes. Retain qualified committed-target accounting and read-only verified assistant. '
        'Add only the existing5s process-tree CUDA/graph capture with its supervised native lifetime, '
        'read-only Nsight mount, fresh port/state and existing profile timer.480s warmup+120s observation, '
        '24CPU/188GiB Docker/208GiB queue RAM,1800s whole-job bound, physical GPUs0–5 only. '
        'Diagnostic only: profiling affects the run; no speedup, task-quality,600s or >50% claim.')
    write(HERE/'run_spec.json', spec)
    shutil.copytree(prepared, HERE/'prepared_sources')
    write(HERE/'admission_decision.json', dict(scope=spec['user_policy'],
        decision='Identify native MTP target/draft/verification costs, CUDA activity and host launch gaps '
            'under the actual actor workload before changing speculative depth or kernels.',
        cost='Exclusive GPUs0–5;24CPU/208GiB queue and188GiB Docker;480s warmup+120s observation, '
            '5s CUDA capture;1800s whole-job deadline. GPU6 excluded.',
        cheaper_evidence='The audited unprofiled V253 run establishes useful throughput and native '
            'counter activity, but counters do not measure stage costs. V205 profiles non-speculative '
            'execution and omits assistant and verification work. Small eager compatibility calls do '
            'not reproduce loaded batching, cached-prefix histories, native graphs or host contention.',
        limitations='Use the corrected V214 capture-interval/launch joins and independently aligned '
            'scheduler clocks. Graph spans contain internal gaps; activity union is not MFU. '
            'No acceptance-derived useful work or causal speedup from dynamic trajectories.',
        retention='Preserve all partial/completed attempts, sources and failures. Raw reports/SQLite '
            'stay on Alex with SHA manifests and actual capture clocks in the CPU closure.'))
    job.update(label='adk-e2b-qat-MTP2-uni-nsys5-setup8-b128-w480-m120-20261018-v261',
        command=[str(ROOT/'benchmarks/.venv/bin/python'), str(ROOT/'benchmarks/training_perf/inference_adk_qat_mtp_adk.py'),
            '--spec', str(HERE/'run_spec.json'), '--output', '{output}'], decision=spec['user_policy'])
    paths = [Path(__file__), HERE/'run_spec.json', HERE/'admission_decision.json',
        HERE/'compaction_state_initial.json', PRIOR/'closed_audit.json', PRIOR/'per_gpu_work_v260.json',
        PROFILE/'closed_audit.json', PROFILE/'job.json',
        *[path for path in (HERE/'prepared_sources').rglob('*') if path.is_file()]]
    job['source_sha256'].update({str(path): sha(path) for path in paths})
    write(HERE/'job.json', job)
    cpu = read(HERE.parent/'mtp_closed_audit_job_v258.json')
    cpu.update(label='adk-e2b-qat-MTP2-nsys5-closed-audit-CPU-20261018-v262',
        decision='Only after successful terminal V261: independently verify useful work, native MTP '
            'counter activity, source/hardware hashes, retained attempts and actual5s CUDA capture. '
            'Use corrected capture-interval filtering and require campaign/Nsight clock anchors within5ms. '
            'Read useful work over the identical capture window.1CPU/4GiB/900s, no GPU or new inference. '
            'No causal speedup, task-quality,600s or >50% qualification.')
    cpu['command'][cpu['command'].index('--script')+1] = str(HERE.parent/'retain_and_audit_v262.py')
    cpu['source_sha256'] = {path:digest for path,digest in cpu['source_sha256'].items()
        if Path(path).name not in ('retain_and_audit_v258.py', 'retain_and_audit_v260.py')}
    cpu_paths = [HERE.parent/'retain_and_audit_v262.py', HERE/'job.json', HERE/'run_spec.json',
        HERE/'admission_decision.json', *[ROOT/'benchmarks/training_perf'/name for name in (
            'inference_adk_qat_nsys_gaps.py', 'test_inference_adk_qat_nsys_gaps.py',
            'inference_adk_qat_launch_gaps.py', 'gpu_queue.py')]]
    cpu['source_sha256'].update({str(path):sha(path) for path in cpu_paths})
    write(HERE/'closure_job_v262.json', cpu)
    print(job['label'], len(job['source_sha256']))
