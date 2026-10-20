"""Independently reconcile and retain the two completed numerical probes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
HERE = BASE / 'preparation'
PREP = HERE / 'quality_divergence_probe_v736'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def audit(architecture, rank):
    from inference_adk_qat_mtp_compatibility import validate_runtime
    spec = read(PREP / (architecture + '_spec.json'))
    recipe = read(PREP / (architecture + '_job.json'))
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / recipe['label']
    receipt, launch, actual = [read(job / name) for name in ('receipt.json', 'launch.json', 'job.json')]
    assert receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['finished_utc']
    assert actual == recipe and launch['gpus'] == actual['gpus'] == [rank]
    assert launch['source_sha256'] == actual['source_sha256']
    for digest in actual['source_sha256'].values():
        assert sha(job / 'sources' / digest) == digest
    capture = Path(spec['capture'])
    manifest = read(capture / 'manifest.json')
    assert sha(capture / 'requests.jsonl') == manifest['requests_sha256']
    cases = [json.loads(line) for line in (capture / 'requests.jsonl').read_text().splitlines()]
    assert len(cases) == 3 and {row['rank'] for row in cases} == {rank}
    work = Path(spec['work']) / 'results'
    result = read(work / 'results.json')
    assert result == read(job / 'worker/completion.json') and result['passed']
    assert result['GPU_UUID'] == manifest['GPU_UUID'] and result['APC_enabled']
    validate_runtime(result['runtime'], draft_tokens=2)
    rows = [json.loads(line) for line in (work / 'responses.jsonl').read_text().splitlines()]
    assert result['responses'] == rows and len(rows) == 54
    phases = ('native_before', 'M32', 'native_after')
    kinds = ('serial_before', 'serial_logprobs', 'serial_after', 'serial_warm', 'batch_cold', 'batch_warm')
    lookup = {(row['phase'], row['kind'], row['dataset'], row['index']): row for row in rows}
    expected = {(phase, kind, case['dataset'], case['index']) for phase in phases for kind in kinds for case in cases}
    assert len(lookup) == len(rows) and set(lookup) == expected
    for row in rows:
        case = next(item for item in cases if (item['dataset'], item['index']) == (row['dataset'], row['index']))
        assert row['rank'] == rank and row['prompt_tokens'] == len(case['prompt_token_ids'])
        assert len(row['output_token_ids']) == 1 and row['finish_reason'] in ('stop', 'length')
        assert 0 <= row['cached_tokens'] < row['prompt_tokens'] and row['prompt_tokens'] + 1 <= 32768
        assert type(row['output_token_ids'][0]) is int and row['output_token_ids'][0] >= 0
        if row['kind'] in ('serial_before', 'serial_logprobs', 'serial_after'):
            assert row['cached_tokens'] == 0
        elif row['kind'] in ('serial_warm', 'batch_warm'):
            assert row['cached_tokens'] > 0
        if row['kind'] in ('serial_before', 'serial_after'):
            assert row['logprobs'] is None
        else:
            assert len(row['logprobs']) >= 2 and str(row['output_token_ids'][0]) in row['logprobs']
            assert all(math.isfinite(value) for value in row['logprobs'].values())
    assert result['phases'] == read(work / 'phases.json')
    for phase, expected_phase in zip(result['phases'], phases, strict=True):
        policy = phase['policy']
        assert phase['phase'] == expected_phase and policy['installed']
        assert policy['enabled'] == (expected_phase == 'M32') and policy['query_tile'] == 32
        assert (policy['selected_calls'] > 0) if expected_phase == 'M32' else policy['selected_calls'] == 0
        assert policy['helper_sha256'] == 'd52256e352eea28fdb64e2f2ddef3e52f88fb7858a6e4c576c97d612803d7e17'
    neutral = all(len({(tuple(lookup[phase, kind, case['dataset'], case['index']]['output_token_ids']),
        lookup[phase, kind, case['dataset'], case['index']]['finish_reason']) for kind in
        ('serial_before', 'serial_logprobs', 'serial_after')}) == 1 for phase in phases for case in cases)
    comparisons = []
    for case in cases:
        for kind in kinds[1:2] + kinds[3:]:
            a, b, c = [lookup[phase, kind, case['dataset'], case['index']] for phase in phases]
            common = set(a['logprobs']) & set(b['logprobs']) & set(c['logprobs'])
            comparisons.append(dict(dataset=case['dataset'], index=case['index'], kind=kind,
                native_tokens_repeat=a['output_token_ids'] == c['output_token_ids'],
                candidate_token_changed=a['output_token_ids'] != b['output_token_ids'], shared_top_tokens=len(common),
                native_repeat_max_logprob_delta=max((abs(a['logprobs'][token] - c['logprobs'][token]) for token in common), default=None),
                candidate_max_logprob_delta=max((abs(a['logprobs'][token] - b['logprobs'][token]) for token in common), default=None),
                top_two_logprob_gaps={name: sorted(row['logprobs'].values(), reverse=True)[0] -
                    sorted(row['logprobs'].values(), reverse=True)[1] for name, row in [('before', a), ('M32', b), ('after', c)]}))
    assert comparisons == result['comparisons'] and neutral == result['observer_token_neutral']
    repeats = all(row['native_tokens_repeat'] for row in comparisons)
    changes = sum(row['candidate_token_changed'] for row in comparisons)
    assert repeats == result['native_tokens_repeat'] and changes == result['candidate_token_changes']
    retain = runpy.run_path(str(HERE / 'retain_closed_setup_v490.py'))['retain']
    retained = retain(recipe['label'], 'runs_logit_divergence_' + architecture + '_v736')
    record = BASE / retained['name']
    raw = {}
    for source in [*sorted(path for path in work.rglob('*') if path.is_file()), capture / 'manifest.json', capture / 'requests.jsonl']:
        assert not source.is_symlink()
        relative = Path('model_outputs') / source.relative_to(work) if source.is_relative_to(work) else Path('input') / source.name
        target = record / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        stored, digest = [], hashlib.sha256()
        with source.open('rb') as stream:
            while chunk := stream.read(64 * 2**20):
                part = target if source.stat().st_size <= 64 * 2**20 else target.with_name(target.name + f'.part{len(stored):03d}')
                with part.open('xb') as out:
                    out.write(chunk)
                digest.update(chunk)
                assert sha(part) == hashlib.sha256(chunk).hexdigest()
                stored.append(str(part.relative_to(ROOT)))
        assert digest.hexdigest() == sha(source)
        raw[str(source)] = dict(bytes=source.stat().st_size, sha256=digest.hexdigest(), stored_paths=stored)
    write(record / 'model_output_retention_v739.json', raw)
    summary = dict(architecture=architecture, physical_rank=rank, source_pins_verified=len(actual['source_sha256']),
        responses=54, native_runtime_verified=True, APC_enabled=True, observer_token_neutral=neutral,
        native_tokens_repeat=repeats, candidate_token_changes=changes, comparisons=comparisons,
        queue_retention=retained, raw_model_bytes=sum(row['bytes'] for row in raw.values()),
        whole_job_seconds=receipt['wall_seconds'], record=str(record), quality_or_performance_promoted=False)
    write(record / 'closed_observation_v739.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    results = [audit(architecture, rank) for architecture, rank in [('sm120', 0), ('sm89', 2)]]
    result = dict(passed=True, observations_complete=True, per_architecture=results,
        numerical_or_quality_promoted=False, useful_MFU_qualified=False,
        scope='Independently reconciled108one-token diagnostic responses, actual cold/warmAPC, source/native '
              'runtime and M32dispatch plus original/error/observer controls. Preserve all observed variability; '
              'no raw-logit/FP64, original cached-decode trajectory, productionB128/graph/full32K, causal '
              'whole-model quality, serving or performance/MFU qualification.')
    write(PREP / 'closed_observation_v739.json', result)
    files = {}
    for directory in [PREP, *[Path(row['record']) for row in results]]:
        for path in directory.rglob('*'):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    write(PREP / 'complete_files_v739.json', dict(files=files, source_sha256=sha(__file__)))
    write(args.output / 'completion.json', result)
    print(json.dumps(dict(passed=True, files=len(files), controls=[{key: row[key] for key in
        ('architecture', 'observer_token_neutral', 'native_tokens_repeat', 'candidate_token_changes')} for row in results])))
