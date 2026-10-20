"""Retain the one frozen quality pair and describe observed serving variation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PREP = HERE / 'quality_pair_closure_v716'
MAX_BYTES = 64 * 2**20
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_quality import COUNTS
from inference_adk_qat_quality_benchmark_gate import assess


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    if path.exists():
        assert read(path) == value, 'Preserve differing existing evidence'
        return
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def rows(path):
    items = [json.loads(line) for line in Path(path).read_text().splitlines()]
    result = {(row['dataset'], row['index']): row for row in items}
    assert len(items) == len(result) == sum(COUNTS.values())
    assert Counter(row['dataset'] for row in items) == COUNTS
    return result


def compare(old, new):
    assert old.keys() == new.keys()
    details = []
    for key in sorted(old):
        a, b = old[key], new[key]
        assert a['request'] == b['request']
        assert a['prompt_token_ids'] == b['prompt_token_ids']
        assert a['rank'] == b['rank'] == a['index'] % 6
        assert a['checkpoint_sha256'] == b['checkpoint_sha256']
        assert type(a['passed']) is type(b['passed']) is bool
        x, y = [row['reply']['choices'][0] for row in (a, b)]
        before, after = x['token_ids'], y['token_ids']
        prefix = next((i for i, (u, v) in enumerate(zip(before, after)) if u != v),
                      min(len(before), len(after)))
        details.append(dict(dataset=key[0], index=key[1], rank=a['rank'],
            architecture='SM120' if a['rank'] in (0, 1, 5) else 'SM89',
            reference_passed=a['passed'], passed=b['passed'],
            token_identical=before == after, common_prefix_tokens=prefix,
            reference_tokens=len(before), candidate_tokens=len(after),
            reference_finish=x['finish_reason'], candidate_finish=y['finish_reason']))
    groups = {}
    for name, select in [('all', lambda row: True),
                         *[(kind, lambda row, kind=kind: row['dataset'] == kind) for kind in COUNTS],
                         *[(f'rank{rank}', lambda row, rank=rank: row['rank'] == rank) for rank in range(6)]]:
        chosen = [row for row in details if select(row)]
        groups[name] = dict(examples=len(chosen),
            reference_correct=sum(row['reference_passed'] for row in chosen),
            candidate_correct=sum(row['passed'] for row in chosen),
            gained=sum(not row['reference_passed'] and row['passed'] for row in chosen),
            lost=sum(row['reference_passed'] and not row['passed'] for row in chosen),
            token_identical=sum(row['token_identical'] for row in chosen),
            first_token_changed=sum(not row['token_identical'] and row['common_prefix_tokens'] == 0 for row in chosen),
            finish_transitions=dict(Counter(row['reference_finish'] + '->' + row['candidate_finish'] for row in chosen)),
            lost_finish_transitions=dict(Counter(row['reference_finish'] + '->' + row['candidate_finish']
                for row in chosen if row['reference_passed'] and not row['passed'])),
            gained_finish_transitions=dict(Counter(row['reference_finish'] + '->' + row['candidate_finish']
                for row in chosen if not row['reference_passed'] and row['passed'])))
        group = groups[name]
        assert group['candidate_correct'] - group['reference_correct'] == group['gained'] - group['lost']
        assert sum(group['finish_transitions'].values()) == len(chosen)
    assert sum(groups[kind]['examples'] for kind in COUNTS) == groups['all']['examples']
    assert sum(groups[f'rank{rank}']['examples'] for rank in range(6)) == groups['all']['examples']
    return dict(groups=groups, paired_score_diagnostic=assess(details, COUNTS), details=details,
        scope='Descriptive comparison of the same frozen items. This is not a new reference, '
              'independent extra examples, a causal comparison or a population serving-variance estimate.')


def main(output):
    output.mkdir(parents=True)
    candidates = [('quality_MTP2_native_control_v692', '705', '692'),
                  ('quality_native_AA_v710', '710', '710')]
    original_retain = runpy.run_path(str(HERE / 'retain_closed_setup_v490.py'))['retain']
    def retain(label, name):
        destination = BASE / name
        manifest = destination / 'retention_manifest.json'
        if not manifest.exists():
            return original_retain(label, name)
        saved = read(manifest)
        job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label
        assert saved['label'] == label and saved['receipt'] == read(job / 'receipt.json')
        assert not saved['receipt']['timed_out'] and saved['source_snapshots_verified']
        for row in saved['files']:
            path = destination / row['path']
            assert path.stat().st_size == row['bytes'] and sha(path) == row['sha256']
        recipe = read(destination / 'job.json')
        assert set(recipe['source_sha256'].values()) <= {path.name for path in (destination / 'sources').iterdir()}
        for path in (destination / 'sources').iterdir():
            assert sha(path) == path.name
        return dict(name=name, files=len(saved['files']), bytes=sum(row['bytes'] for row in saved['files']), exit_code=saved['receipt']['exit_code'])
    archives, record_dirs, closed, raw_parts = [], [], {}, {}
    for name, audit_version, version in candidates:
        prep = HERE / name
        result = read(prep / 'closed_audit_v705.json')
        assert result['passed'] and result['full_corpus_complete'] and result['examples'] == 1501
        assert result['prefix_cache']['APC_enabled_all_six']
        spec = read(prep / 'run_spec.json')
        run = Path(result['run'])
        record = Path(spec['records']) / run.name
        assert sha(record / 'functional/outputs.jsonl') == result['outputs_sha256']
        assert sha(result['outputs']) == result['outputs_sha256']
        raw = {}
        for path, item in read(record / 'hardware_artifact_manifest.json').items():
            source = Path(path)
            assert source.stat().st_size == item['bytes'] and sha(source) == item['sha256']
            target = record / 'hardware_raw' / source.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            stored = []
            with source.open('rb') as stream:
                while chunk := stream.read(MAX_BYTES):
                    part = target if item['bytes'] <= MAX_BYTES else target.with_name(target.name + f'.part{len(stored):03d}')
                    if not part.exists():
                        with part.open('xb') as out:
                            out.write(chunk)
                    assert sha(part) == hashlib.sha256(chunk).hexdigest()
                    stored.append(str(part.relative_to(ROOT)))
            assert sum((ROOT / name).stat().st_size for name in stored) == item['bytes']
            digest = hashlib.sha256()
            for stored_path in stored:
                with (ROOT / stored_path).open('rb') as stream:
                    while chunk := stream.read(2**20):
                        digest.update(chunk)
            assert digest.hexdigest() == item['sha256']
            raw[path] = dict(**item, stored_paths=stored)
            raw_parts[item['sha256']] = raw[path]
        write(record / 'raw_artifact_retention_v716.json', raw)
        gpu = read(prep / 'job.json')
        audit = read(prep / f'audit_job_v{audit_version}.json')
        archives.append(retain(gpu['label'], f'runs_quality_generation_queue_v{version}'))
        archives.append(retain(audit['label'], f'runs_quality_independent_audit_CPU_v{audit_version}'))
        record_dirs.append(record)
        closed[name] = result
    archives.append(retain('adk-e2b-qat-frozen-quality-pair-retention-CPU-20261020-v721', 'runs_quality_pair_failed_retention_CPU_v721'))
    candidate, native = [closed[name] for name, _, _ in candidates]
    assert not candidate['candidate_frozen_benchmark_and_numerical_passed']
    assert not candidate['paired_quality_passed']
    assert native['native_AA_can_replace_reference'] is False
    reference = read(HERE / 'quality_MTP2_nonregression_v680/prospective_protocol_v680.json')
    assert sha(reference['reference']) == reference['reference_sha256']
    original_rows = rows(reference['reference'])
    candidate_rows, native_rows = rows(candidate['outputs']), rows(native['outputs'])
    comparisons = dict(native_AA_vs_original=compare(original_rows, native_rows),
                       MTP2_vs_original=compare(original_rows, candidate_rows),
                       MTP2_vs_fresh_native_diagnostic=compare(native_rows, candidate_rows))
    assert comparisons['MTP2_vs_original']['paired_score_diagnostic'] == candidate['paired_quality']
    assert comparisons['native_AA_vs_original']['paired_score_diagnostic'] == native['native_AA_vs_original_diagnostic']
    write(PREP / 'observed_variation_v716.json', comparisons)
    result = dict(passed=True, evidence_complete=True, archives=archives,
        actual_generation_order=['MTP2', 'fresh_native_AA'], original_reference_unchanged=True,
        candidate_quality_passed=False, original_reference_scores=reference['minimum_correct_scores'],
        MTP2_scores=candidate['scores'], native_AA_scores=native['scores'],
        all_six_APC_verified=True, promoted=False,
        limitations='Original finite frozen-score rule fails GSM8K. One fresh native repeat diagnoses '
            'observed variation only. No causal kernel attribution, retry, lower reference, '
            'task-accuracy, sustained600s MFU or equivalent-quality performance qualification.')
    write(PREP / 'closed_pair_v716.json', result)
    files, large = {}, {}
    for directory in [PREP, *record_dirs, *[BASE / archive['name'] for archive in archives]]:
        for path in sorted(directory.rglob('*')):
            if path.is_file():
                assert not path.is_symlink()
                if path.stat().st_size > MAX_BYTES:
                    digest = sha(path)
                    assert digest in raw_parts
                    large[str(path.relative_to(ROOT))] = raw_parts[digest]
                    continue
                files[str(path.relative_to(ROOT))] = dict(bytes=path.stat().st_size, sha256=sha(path))
    write(PREP / 'complete_files_v716.json', dict(files=files, large_file_reconstructions=large,
                                               source_sha256=sha(__file__)))
    write(output / 'completion.json', result)
    print(json.dumps(dict(passed=True, files=len(files), candidate_quality_passed=False,
                         pair_groups={k: v['groups'] for k, v in comparisons.items()})))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
