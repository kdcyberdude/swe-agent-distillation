"""Retain both predetermined quality/energy outcomes, regardless of score verdict."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PLAN = HERE/'MTP1_quality_mem96_goal45_v502_cache'
MAX_BYTES = 64*2**20
sys.path.insert(0, str(ROOT/'benchmarks/training_perf'))


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.exists():
        assert read(path) == value, 'Preserve differing existing evidence'
    else:
        with path.open('x') as stream:
            stream.write(json.dumps(value, indent=2)+'\n')


def main(output):
    output.mkdir(parents=True)
    helper = runpy.run_path(str(HERE/'close_quality_pair_v726.py'))
    retain = runpy.run_path(str(HERE/'retain_closed_setup_v490.py'))['retain']
    original = read(HERE/'prospective_MTP1_quality_energy_v502_cache/protocol.json')
    assert sha(original['original_reference']) == original['original_reference_sha256']
    original_rows = helper['rows'](original['original_reference'])
    closed, records, archives, generation_order = {}, [], [], []
    reconstructions = {}
    for token, name in [('AA','quality_native_AA_energy_mem96_goal45_v502_cache'),
                        ('MTP1','quality_MTP1_energy_mem96_goal45_v502_cache')]:
        prep = HERE/name
        result = read(prep/'closed_audit_goal45_v502_cache.json')
        assert result['passed'] and result['full_corpus_complete'] and result['examples'] == 1501
        assert result['prefix_cache']['APC_enabled_all_six'] and result['whole_job_energy']['valid']
        spec = read(prep/'run_spec.json');run = Path(result['run'])
        record = Path(spec['records'])/run.name
        assert sha(record/'functional/outputs.jsonl') == sha(result['outputs']) == result['outputs_sha256']
        raw = {}
        for filename, item in read(record/'hardware_artifact_manifest.json').items():
            source = Path(filename)
            assert source.is_relative_to(run) and source.stat().st_size == item['bytes']
            assert sha(source) == item['sha256']
            target = record/'hardware_raw'/source.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            stored = []
            with source.open('rb') as stream:
                while chunk := stream.read(MAX_BYTES):
                    part = target if item['bytes'] <= MAX_BYTES else target.with_name(target.name+f'.part{len(stored):03d}')
                    if not part.exists():
                        with part.open('xb') as out:out.write(chunk)
                    assert sha(part) == hashlib.sha256(chunk).hexdigest()
                    stored.append(str(part.relative_to(ROOT)))
            assert sum((ROOT/p).stat().st_size for p in stored) == item['bytes']
            digest = hashlib.sha256()
            for filename in stored:
                with (ROOT/filename).open('rb') as stream:
                    while chunk := stream.read(2**20):digest.update(chunk)
            assert digest.hexdigest() == item['sha256']
            raw[str(source)] = dict(**item, stored_paths=stored)
            reconstructions[item['sha256']] = raw[str(source)]
        write(record/'raw_artifact_retention_goal45_v502_cache.json', raw)
        ignore = record/'.gitignore'
        expected_ignore = '# Exact maintained submission source archive.\n!prepared_sources/submission.zip\n'
        if ignore.exists():
            assert ignore.read_text() == expected_ignore
        else:
            ignore.write_text(expected_ignore)
        for kind, recipe in [('generation', read(prep/'job.json')), ('audit_CPU', read(prep/'audit_job.json'))]:
            archives.append(retain(recipe['label'], f'runs_quality_{token}_{kind}_mem96_goal45_v502_cache'))
            if kind == 'generation':
                launch = read(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']/'launch.json')
                generation_order.append((launch['started_utc'], token))
        records.append(record);closed[token] = result
    candidate, native = closed['MTP1'], closed['AA']
    assert native['native_AA_can_replace_reference'] is False
    comparisons = dict(native_AA_vs_original=helper['compare'](original_rows, helper['rows'](native['outputs'])),
        MTP1_vs_original=helper['compare'](original_rows, helper['rows'](candidate['outputs'])),
        MTP1_vs_fresh_native_diagnostic=helper['compare'](helper['rows'](native['outputs']), helper['rows'](candidate['outputs'])))
    assert comparisons['MTP1_vs_original']['paired_score_diagnostic'] == candidate['paired_quality']
    assert comparisons['native_AA_vs_original']['paired_score_diagnostic'] == native['native_AA_vs_original_diagnostic']
    write(PLAN/'observed_variation.json', comparisons)
    a, b = native['whole_job_energy'], candidate['whole_job_energy']
    comparable = bool(candidate['candidate_frozen_benchmark_and_numerical_passed']
                      and native['native_AA_vs_original_diagnostic']['paired_quality_passed'])
    costs = dict(native_AA=a, MTP1=b, both_observed_frozen_score_floors_passed=comparable,
        observed_native_over_MTP1_complete_child_time_ratio=a['seconds']/b['seconds'],
        observed_native_over_MTP1_board_energy_ratio_bounds=[a['lower_joules']/b['upper_joules'],
            a['upper_joules']/b['lower_joules']] if b['lower_joules'] > 0 else None,
        equivalent_quality_comparison_qualified=comparable,
        scope='Same frozen1501items, original physical routing/caps and complete child controller '
              'scope, selected six boards only. Original reference is unchanged. Ratios describe '
              'one observed pair; no population variability, host energy or causal speedup claim. '
              'If either run misses an original score floor, no equivalent-quality saving is claimed. '
              'Native serial configuration uses12CPU/64GiBDocker; candidate uses26CPU/200GiB; '
              'both queue allocations reserve26CPU/208GiB and exclusiveGPUs0-5.')
    write(PLAN/'whole_quality_costs.json', costs)
    result = dict(passed=True, evidence_complete=True, archives=archives,
        actual_generation_order=[token for _,token in sorted(generation_order)],
        original_reference_unchanged=True, original_reference_scores=original['minimum_correct'],
        candidate_quality_passed=candidate['candidate_frozen_benchmark_and_numerical_passed'],
        MTP1_scores=candidate['scores'], native_AA_scores=native['scores'],
        all_six_APC_verified=True, whole_quality_counter_energy_verified=True,
        equivalent_quality_cost_comparison_qualified=comparable, promoted=False,
        goal_target_MFU_percent=45, sustained600s_and_all_ten_minutes_above45=False,
        limitations='Finite original frozen-score gate and separate paired population uncertainty. '
            'One fresh native repeat never replaces the original reference. No retry, lowered '
            'floor, causal kernel attribution, ADK task-accuracy or sustained MFU qualification.')
    write(PLAN/'closed_pair.json', result)
    files, large = {}, {}
    for directory in [PLAN, *records, *[BASE/a['name'] for a in archives]]:
        for path in sorted(directory.rglob('*')):
            if not path.is_file():continue
            assert not path.is_symlink()
            if path.stat().st_size > MAX_BYTES:
                digest = sha(path);assert digest in reconstructions
                large[str(path.relative_to(ROOT))] = reconstructions[digest]
            else:
                files[str(path.relative_to(ROOT))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    write(PLAN/'complete_files.json', dict(files=files, large_file_reconstructions=large,
        source_sha256=sha(Path(__file__))))
    write(output/'completion.json', result)
    print(json.dumps(dict(passed=True, files=len(files), candidate_quality_passed=result['candidate_quality_passed'],
        MTP1_scores=candidate['scores'], native_AA_scores=native['scores'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
