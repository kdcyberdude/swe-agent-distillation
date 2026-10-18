"""Prepare a fixedB128 API scale-out comparison; do not launch it here."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v15'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_fork_api6_b128_p8192_w240_m120_v15')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text())
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate

if __name__ == '__main__':
    oldprep = BASE / 'preparation/fork_b128_p8192_w240_m120_v14'
    spec, oldjob = load(oldprep / 'run_spec.json'), load(oldprep / 'job.json')
    assert shutil.disk_usage(ART.parent).free > 100 * 2**30
    PREP.mkdir()
    ART.mkdir()
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        assert sha(source) == digest
        target = ART / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    for name in ('runtime.py', 'context_monitor.py'):
        shutil.copyfile(ROOT / 'benchmarks/official_adk' / name, ART / name)
    config = load(ART / 'run-config.json')
    config.update(native_vllm_cli=True, port=20533)
    config['vllm_extra_args'] += ['--api-server-count', '6']
    (ART / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    spec.update(prepared=str(ART), records=str(BASE / 'runs_fork_api6_b128_p8192_w240_m120_v15'),
        user_policy='768 independent official ADK sessions,128 perGPU;240second continuous warm-up '
            'then120second diagnostic, sameB128/P8192 asV14. Use the native six-API-process CLI '
            'instead of the legacy single-API entrypoint; sameTP1/PP1/DP6, original QAT,32K, '
            'native arithmetic/KV/sampling/tools and persistent adaptive compaction. '
            'No synthetic work, duplicate quality reference, batch sweep or quality/sustained-MFU claim.')
    spec['prepared_sources_sha256'] = {name: sha(ART / name) for name in spec['prepared_sources_sha256']}
    for name in spec['prepared_sources_sha256']:
        target = PREP / 'prepared_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ART / name, target)
    (PREP / 'run_spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    shutil.copyfile(oldprep / 'compile_cache_manifest.json', PREP / 'compile_cache_manifest.json')
    paths = [Path(p) for p in oldjob['source_sha256']
             if '/preparation/fork_b128_p8192_w240_m120_v14/' not in p]
    paths += [Path(__file__), PREP / 'run_spec.json', PREP / 'compile_cache_manifest.json',
        BASE / 'preparation/native_cli_compaction_CPU_v15.txt', oldprep / 'closed_audit.json',
        BASE / 'preparation/audit_fork_v14.py', BASE / 'preparation/native_cli_route_probe_v15.py']
    paths += list((PREP / 'prepared_sources').rglob('*'))
    job = oldjob | dict(label='adk-e2b-qat-fork-api6-b128-p8192-w240-m120-20261017-v15',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in paths if p.is_file()},
        decision='V14 closes120seconds at17.499–17.630% useful MFU,12,450.54 actual sampled tokens/s '
            'and24,991.6 uncached prefill tokens/s,2394.71W, zero task/context errors and19 verified summaries '
            'at learned17K. All74pins and21hardware artifacts verify. CPU average21.82cores,zero measured '
            'throttling,141.39GiB memory,281.07GiB scratch minimum. But the deprecated SDK entrypoint '
            'launches only oneAPI process for all sixGPU replicas:35/43 measured metrics requests time out, '
            'only23–55 running requests perengine observed,zero waiting/preemptions and<35%KV occupancy. '
            'Native vLLM0.30 CLI source independently confirms API scale-out is only dispatched viaCLI. '
            '31 actualSDK/runtime/compaction CPU checks pass, including exact server flag/rank preservation. '
            'Compare fixedB128/P8192 with sixnative API workers,240warm+120diagnostic; no arithmetic, '
            'KV, generation or tools change. Retain all failures/partials and 32K adaptive17K state. '
            '24CPU/160GiB container/180GiB queue/exclusiveGPUs0–5/no6/1800souter. '
            'A later bestcandidate still needs all1221 QAT-reference-correct cases and sustained600s above50%.')
    validate(job)
    (PREP / 'job.json').write_text(json.dumps(job, indent=2) + '\n')
    print(PREP / 'job.json')
