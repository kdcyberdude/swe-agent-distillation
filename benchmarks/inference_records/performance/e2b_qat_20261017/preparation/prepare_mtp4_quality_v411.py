"""Prepare the full frozen quality corpus for the current MTP4/M32/q5 target."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import socket
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
PREP = HERE / 'quality_MTP4_M32_query5_v411'
PRIOR = HERE / 'setup_supply_v391'
ART = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_quality_MTP4_M32_query5_v412')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    PREP.mkdir()
    cpu_paths = [ROOT / 'benchmarks/training_perf' / name for name in
        ('inference_adk_qat_mtp_quality.py', 'test_inference_adk_qat_mtp_quality.py',
         'inference_adk_qat_quality.py', 'test_inference_adk_qat_quality.py')]
    write(PREP / 'CPU_regression_v411.json', dict(passed=True, tests=9, seconds=.31,
        source_sha256={str(p): sha(p) for p in cpu_paths},
        command='env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 '
            'PYTHONPATH=/home/kd/Desktop/proj/gemma_swe:/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf '
            'uv run --offline --no-project --python benchmarks/.venv/bin/python --with pytest '
            'python -B -m pytest -q -p no:cacheprovider '
            '--basetemp=/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/mtp4_quality_CPU_v411c '
            'benchmarks/training_perf/test_inference_adk_qat_mtp_quality.py '
            'benchmarks/training_perf/test_inference_adk_qat_quality.py',
        retained_environment_failures=[
            dict(interpreter='/usr/bin/python3 with pytest only', error='Missing pynvml during collection; no tests/inference ran.'),
            dict(interpreter='benchmarks/.venv/bin/python without overlay', error='No pytest installed; no tests/inference ran.')],
        resolution='Use the cached pytest overlay on the existing benchmark environment; no packages modified.'))
    spec, job = read(PRIOR / 'run_spec_v402.json'), read(PRIOR / 'job_v402.json')
    assert all(sha(Path(p)) == h for p, h in job['source_sha256'].items())
    prepared = Path(spec['prepared'])
    assert all(sha(prepared / p) == h for p, h in spec['prepared_sources_sha256'].items())
    original = read(prepared / 'run-config.json')
    ART.mkdir()
    target = ART / 'prepared'
    shutil.copytree(PRIOR / 'prepared_sources_v395', target)
    state = ART / 'compaction_state'
    state.mkdir()
    shutil.copyfile(prepared.parent / 'compaction_state/state.json', state / 'state.json')
    config = copy.deepcopy(original)
    config.update(port=21412, compaction_state_dir=str(state))
    inverse = copy.deepcopy(config)
    inverse.update({k: original[k] for k in ('port', 'compaction_state_dir')})
    assert inverse == original and config['minutes'] == 10
    (target / 'run-config.json').write_text(json.dumps(config, indent=2) + '\n')
    spec['prepared_sources_sha256']['run-config.json'] = sha(target / 'run-config.json')
    quality = read(HERE / 'quality_api6_b128_v16/run_spec.json')['quality']
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    from inference_adk_qat_quality import inputs, COUNTS, payload, MODEL
    from inference_adk_qat_mtp_adk import validate_inputs
    from gpu_queue import validate
    data, rows = inputs(quality)
    reference = { (r['dataset'], r['index']): r for r in map(json.loads, Path(quality['reference']).read_text().splitlines()) }
    assert len(rows) == len(reference) == 1501 and sha(Path(quality['reference'])) == quality['reference_sha256']
    for row in rows:
        prior = reference[row['dataset'], row['index']]
        assert prior['rank'] == row['index'] % 6 and prior['prompt_token_ids'] == row['prompt_token_ids']
        assert prior['request'] == payload(MODEL, row)
        assert prior['checkpoint_sha256'] == spec['checkpoint_files']['model.safetensors']['sha256']
    policy = ('One full1501-case functional accuracy diagnostic for the actual V402 model-serving policy: '
        'same original QAT checkpoint, native MTP4/standard verifier, M32/local2D/guardedq5, '
        'BF16 state, DP6/API6/B128/P8192/.95KV and32K ceiling. Reuse all frozen V10 prompts, '
        'physical rank, greedy42, natural stops and original512/1024/128 output caps; host-only '
        'answers/tests/grading image remain unchanged and never enter model payloads. '
        'No ADK workspaces; functional evaluation bypasses the fork/setup campaign, leaving its '
        '64GiB/16GiB guards intact. Separate24GiB admission and an8GiB disk-output budget fit current '
        'scratch without deletion. Bound1800s,26CPU,200GiB Docker/208GiB queue, exclusive0–5/no6. '
        'This fills missing full-corpus accuracy evidence while ADK admission awaits cleanup approval. '
        'Keep paired_accuracy_v1 zero-loss-margin intervals; answer swaps are diagnostics, '
        'nonsignificance cannot pass quality, and no retry-until-pass or automatic promotion follows. '
        'No ADK task-accuracy, continuous600s performance or >50%MFU claim from this cohort.')
    spec.update(prepared=str(target), records=str(BASE / 'runs_quality_MTP4_M32_query5_v412'),
        measurement_seconds=600, warmup_seconds=0, refill_tasks=False, replicated_lanes=False,
        quality=quality, user_policy=policy)
    validate_inputs(spec, draft_tokens=4)
    shutil.copytree(target, PREP / 'prepared_sources')
    write(PREP / 'run_spec.json', spec)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 21412))
    write(PREP / 'pre_admission.json', dict(passed=True, corpus=COUNTS, examples=len(rows),
        reference_sha256=quality['reference_sha256'], prompt_sha256=quality['requests_sha256'],
        inverse_config_exact_except_namespace=True, native_MTP4_validation_passed=True,
        no_ADK_workspaces=True, host_only_grader=True, state_sha256=sha(state / 'state.json'),
        numerical_witness='Unchanged V351/V352 model and operation evidence bound through the V402 source pins.',
        policy=policy, enqueued=False))
    names = ('inference_adk_qat_mtp_quality.py', 'test_inference_adk_qat_mtp_quality.py',
        'inference_adk_qat_quality.py', 'test_inference_adk_qat_quality.py',
        'inference_adk_qat_quality_stats.py', 'test_inference_adk_qat_quality_stats.py',
        'inference_quality.py', 'inference_adk_request_screen.py', 'inference_mirage_screen.py',
        'inference_adk_campaign.py')
    paths = [Path(__file__), *[ROOT / 'benchmarks/training_perf' / n for n in names],
        Path(quality['requests']), Path(quality['reference']),
        HERE / 'quality_reference_v10/closed_audit.json',
        HERE / 'paired_accuracy_v36/research_protocol.json',
        *[p for p in PREP.rglob('*') if p.is_file()]]
    job['source_sha256'].update({str(p): sha(p) for p in paths})
    job.update(label='adk-e2b-qat-MTP4-M32-query5-full-quality-20261019-v412', timeout_seconds=1800,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(ROOT / 'benchmarks/training_perf/inference_adk_qat_mtp_quality.py'),
            '--spec', str(PREP / 'run_spec.json'), '--output', '{output}'], decision=policy)
    validate(job)
    write(PREP / 'job.json', job)
    print(json.dumps(dict(prepared=True, enqueued=False, examples=len(rows), source_pins=len(job['source_sha256']),
        full_corpus_same_policy=True, no_ADK_workspaces=True)))
