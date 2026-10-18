"""Prepare the full paired QAT quality gate; enqueue only after V17 is assessed."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE / 'preparation/quality_api6_b128_v16'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_quality_api6_b128_v16')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_text())
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from gpu_queue import validate
from inference_adk_qat_quality import inputs

if __name__ == '__main__':
    prior = BASE / 'preparation/fork_api6_b128_p8192_w240_m120_v17'
    spec, oldjob = load(prior / 'run_spec.json'), load(prior / 'job.json')
    reference_spec = load(BASE / 'preparation/quality_reference_v10/run_spec.json')
    reference = BASE / 'runs_quality_reference_v10/20261017T165907Z-ff4c95ac/functional/outputs.jsonl'
    proof = load(BASE / 'preparation/quality_reference_v10/closed_audit.json')
    assert reference.is_file() and proof
    PREP.mkdir()
    ART.mkdir()
    for name, digest in spec['prepared_sources_sha256'].items():
        source = Path(spec['prepared']) / name
        assert sha(source) == digest
        target = ART / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    config = load(ART / 'run-config.json')
    config.update(minutes=10, port=20534)
    (ART / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    quality = reference_spec['quality'] | dict(mode='candidate', reference=str(reference), reference_sha256=sha(reference))
    inputs(quality)
    spec.update(prepared=str(ART), records=str(BASE / 'runs_quality_api6_b128_v16'),
        measurement_seconds=600, warmup_seconds=0, refill_tasks=False, replicated_lanes=False,
        quality=quality, user_policy='Full1501 frozen functional inputs, same QAT checkpoint, '
            'physical rank, greedy42 and original512/1024/128 caps as freshV10 reference. '
            'Candidate API6/B128/P8192; all1221 reference-correct examples must remaincorrect. '
            'Original input IDs, labels and verifier tests remain separated; labels/tests only reach CPU grader. '
            'This is a paired functional quality gate, not timed ADK task accuracy or sustainedMFU.')
    spec['prepared_sources_sha256'] = {name: sha(ART / name) for name in spec['prepared_sources_sha256']}
    for name in spec['prepared_sources_sha256']:
        target = PREP / 'prepared_sources' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ART / name, target)
    (PREP / 'run_spec.json').write_text(json.dumps(spec, indent=2) + '\n')
    paths = [Path(p) for p in oldjob['source_sha256'] if '/fork_api6_b128_p8192_w240_m120_v15/' not in p]
    paths += [ROOT / 'benchmarks/training_perf' / name for name in (
        'inference_adk_qat_quality.py', 'test_inference_adk_qat_quality.py', 'inference_quality.py',
        'inference_mirage_screen.py', 'inference_adk_request_screen.py', 'inference_adk_campaign.py')]
    paths += [Path(__file__), PREP / 'run_spec.json', reference, Path(quality['requests']),
        BASE / 'preparation/paired_quality_input_contract_CPU_v16_v2.txt']
    paths += list((PREP / 'prepared_sources').rglob('*'))
    job = oldjob | dict(label='adk-e2b-qat-full-api6-b128-quality-candidate-20261017-v16',
        timeout_seconds=1800, command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_quality.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'],
        source_sha256={str(p): sha(p) for p in paths if p.is_file()},
        decision='Prepared only: admit after V17 closes and is assessed as the best configuration. '
            'One full matched1501-case candidate comparison against the already closed freshQATV10 control, '
            'without repeating reference generation or reducing the original corpus/caps. '
            'The cheap CPU-only checks cannot establish batched numerical/task quality: six tests now also '
            'reject mismatched reference input IDs or physical routing before inference. '
            'Preserve all1221 reference-correct cases; no newly incorrect example permitted. '
            'Bound1800seconds,24CPU/160GiBcontainer/180GiBqueue/exclusive0–5/no6. '
            'Original QAT32K/BF16KV/APC/native arithmetic,greedy42, original per-case caps,API6/B128/P8192. '
            'This gate is independent of ADK compaction/task accuracy and600secondMFU qualification.')
    validate(job)
    (PREP / 'job.json').write_text(json.dumps(job, indent=2) + '\n')
    print('Prepared only:', PREP / 'job.json')
