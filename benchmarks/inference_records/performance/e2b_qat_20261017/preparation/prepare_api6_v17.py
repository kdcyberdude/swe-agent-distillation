"""Retry the unchanged API6 comparison with verified recovered compiler inputs."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v17'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_fork_api6_b128_p8192_w240_m120_v17')
SEED = ART.parent / 'compiler_seed_recovered_v17'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text())
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate

if __name__ == '__main__':
    oldprep = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v15'
    spec, oldjob = load(oldprep / 'run_spec.json'), load(oldprep / 'job.json')
    manifest = load(SEED / 'manifest.json')
    assert len(manifest['files']) == 2656
    assert [r['relative'] for r in manifest['recovery']['omitted_changed_files']] == ['cache/cuda/index']
    assert all((SEED / row['relative']).stat().st_size == row['bytes']
               and sha(SEED / row['relative']) == row['sha256'] for row in manifest['files'])
    PREP.mkdir()
    ART.mkdir()
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        assert sha(source) == digest
        target = ART / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    config = load(ART / 'run-config.json')
    config.update(port=20535)
    (ART / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    spec.update(prepared=str(ART), records=str(BASE / 'runs_fork_api6_b128_p8192_w240_m120_v17'),
        compile_cache=dict(directory=str(SEED), manifest_sha256=sha(SEED / 'manifest.json')))
    spec['prepared_sources_sha256'] = {name: sha(ART / name) for name in spec['prepared_sources_sha256']}
    for name in spec['prepared_sources_sha256']:
        target = PREP / 'prepared_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ART / name, target)
    (PREP / 'run_spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    shutil.copyfile(SEED / 'manifest.json', PREP / 'compile_cache_manifest.json')
    paths = [Path(p) for p in oldjob['source_sha256']
             if '/preparation/fork_api6_b128_p8192_w240_m120_v15/' not in p]
    paths += [Path(__file__), PREP / 'run_spec.json', PREP / 'compile_cache_manifest.json']
    paths += list((PREP / 'prepared_sources').rglob('*'))
    paths += list((BASE / 'failures/api6_v15_missing_compiler_cache').rglob('*'))
    job = oldjob | dict(label='adk-e2b-qat-fork-api6-b128-p8192-w240-m120-20261017-v17',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in paths if p.is_file()},
        decision=oldjob['decision'] + ' V15 failed before Docker/model launch: its entire2657-file '
            'compiler seed is missing. Original exit1/19.40second receipt, all82 source snapshots and '
            'all14 worker artifacts are retained. A CPU-only read of retained privateV14 cache recovers '
            '2656 original payloads totaling1,109,299,190bytes, each matching the original manifestSHA256. '
            'Only the changedCUDA driver index is omitted for native regeneration. New private seed '
            'and metadata are verified before enqueueing; no model, numerical or sampling change. '
            'This retries the same API6/B128/P8192/240warm+120second comparison; reuse passedCPU checks. '
            'No inference or quality outcome is inferred from V15.')
    validate(job)
    (PREP / 'job.json').write_text(json.dumps(job, indent=2) + '\n')
    print(PREP / 'job.json')
