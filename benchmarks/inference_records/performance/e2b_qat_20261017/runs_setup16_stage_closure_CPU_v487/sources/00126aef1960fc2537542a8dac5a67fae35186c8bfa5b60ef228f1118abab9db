"""Prepare a bounded loaded-API6 profile; assess the queued quality control first."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/fork_api6_b128_p8192_profile100_w240_m120_v21'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_fork_api6_b128_p8192_profile100_w240_m120_v21')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate

if __name__ == '__main__':
    prior = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v17'
    spec, oldjob = read(prior / 'run_spec.json'), read(prior / 'job.json')
    assert read(prior / 'failed_diagnostic_audit.json')['qualified'] is False
    PREP.mkdir(); ART.mkdir()
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        assert sha(source) == digest
        target = ART / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ('benchmark.py', 'fork_worker.py'):
        shutil.copyfile(ROOT / 'benchmarks/official_adk' / name, ART / name)
    config = read(ART / 'run-config.json')
    config.update(port=20536)
    profiler = dict(profiler='torch', torch_profiler_dir='/kaggle/working/kernel_profile',
        ignore_frontend=True, torch_profiler_with_stack=False, torch_profiler_record_shapes=True,
        detailed_trace_annotation=True, max_iterations=100, delay_iterations=5)
    config['vllm_extra_args'] += ['--profiler-config', json.dumps(profiler)]
    (ART / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    spec.update(prepared=str(ART), records=str(BASE / 'runs_fork_api6_b128_p8192_profile100_w240_m120_v21'),
        kernel_profile=True, user_policy='Same native QAT/API6/B128/P8192/32K and adaptive17K state. '
            '240warm+120diagnostic; bounded100-iteration Torch trace begins during the measured interval. '
            'No arithmetic/KV/sampling change; profiler overhead is included, so this cannot qualify sustainedMFU. '
            'RPC/host deadline budgets are corrected; every failed cleanup still invalidates the campaign.')
    spec['prepared_sources_sha256'] = {name: sha(ART / name) for name in spec['prepared_sources_sha256']}
    for name in spec['prepared_sources_sha256']:
        target = PREP / 'prepared_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ART / name, target)
    (PREP / 'run_spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    shutil.copyfile(Path(spec['compile_cache']['directory']) / 'manifest.json', PREP / 'compile_cache_manifest.json')
    paths = [Path(p) for p in oldjob['source_sha256'] if '/inference_records/' not in p]
    paths += [Path(__file__), PREP / 'run_spec.json', PREP / 'compile_cache_manifest.json',
        ROOT / 'benchmarks/tests/test_adk_deadline_protocol.py',
        BASE / 'preparation/deadline_protocol_failure_v21.txt',
        BASE / 'preparation/deadline_protocol_CPU_v21_v2.txt', prior / 'failed_diagnostic_audit.json',
        prior / 'api_scale_observation.json']
    paths += list((PREP / 'prepared_sources').rglob('*'))
    job = oldjob | dict(label='adk-e2b-qat-fork-api6-b128-p8192-profile100-w240-m120-20261017-v21',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in paths if p.is_file()},
        decision='Prepared only; assess the queued full native batched quality control first. '
            'V17 observes23.230–23.377% usefulMFU,46.48k actual prefill/s and8.25k sampled/s, '
            '2094.75W,1494.20/317.61GB/s DRAM read/write,zero context errors and29 natural summaries. '
            'It fails cleanup: socket operations each reused a relative timeout, while client and host '
            'both had12seconds grace.69 partial episodes omitted from progress remain intact. '
            'Two CPU regressions reproduce the deadline faults. RPC now spends one total budget, '
            'with16seconds reply grace below20seconds host wait; unsuccessful cleanup remains fatal. '
            'All56 relevant CPU/process/retention regressions pass. '
            'Profile the loaded native6-API/B128/P8192 path with100iterations after warm-up, '
            'retaining original QAT/BF16 arithmetic/KV/sampling and adaptive32K/17K. '
            'This combines the necessary cleanup retry with bottleneck evidence instead of a duplicate '
            'unprofiled batch sweep. Trace overhead remains in this diagnostic and cannot qualify600seconds '
            'or50%MFU. Bound1800s,24CPU/160GiB container/180GiB queue/exclusive0–5/no6.')
    validate(job)
    (PREP / 'job.json').write_text(json.dumps(job, indent=2) + '\n')
    print('Prepared only:', PREP / 'job.json')
