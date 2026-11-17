"""Build a pinned external teacher corpus for the competition ADK protocol."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

from admission import admit_records, normalized_repo, protected_index, rejection_reason, write_jsonl


def source_rejection(row, teacher, effort, protected_repo_names):
    if row['resolved'] != 1:
        return 'not_resolved'
    if row['language'] != 'python':
        return 'not_python'
    if row['license'].casefold() not in {'mit', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause'}:
        return 'repository_license'
    if normalized_repo(row['repo']).rsplit('/', 1)[-1] in protected_repo_names:
        return 'evaluation_repository'
    model = (row.get('metadata') or {}).get('teacher_model') or {}
    if model.get('name') != teacher:
        return 'teacher_mismatch'
    if model.get('reasoning_effort') != effort:
        return 'reasoning_effort_mismatch'
    return None


def unique_tasks(rows):
    selected, seen, duplicates = [], set(), 0
    for row in rows:
        source = row['source']
        key = normalized_repo(source['repo']), source['instance_id']
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        selected.append(row)
    return selected, duplicates


def source_rows(paths):
    import pyarrow.parquet as pq

    def rows(path, name):
        # Project only teacher identity from metadata. Reference/model patch
        # fields are never loaded into this conversion pipeline.
        columns = ['instance_id', 'repo', 'license', 'language', 'trajectory_id',
                   'messages', 'resolved', 'metadata.teacher_model']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
            for row in batch.to_pylist():
                yield row, name

    for group in zip_longest(*(rows(path, name) for path, name in paths)):
        for item in group:
            if item is not None:
                yield item


def main():
    from huggingface_hub import hf_hub_download
    from adk_distillation import convert_episode
    from build_seed import axes, issue_text, normalize_messages, stable_key

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('e4b_distillation_source.json'))
    parser.add_argument('--repository-root', type=Path, required=True)
    parser.add_argument('--system-prompt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--max-tasks', type=int, default=640)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-fraction', type=float, default=0.125)
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    if args.max_tasks < 2 or not 0 < args.validation_fraction < 1:
        parser.error('Require at least two tasks and a validation fraction in (0, 1)')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be new or empty; preserve earlier corpora')
    manifest = json.loads(args.manifest.read_text())
    ids_path = args.repository_root / 'benchmarks/task_ids.json'
    tasks_path = args.repository_root / 'data/tasks.jsonl'
    protected = protected_index((json.loads(line) for line in tasks_path.open() if line.strip()),
                                json.loads(ids_path.read_text()))
    assert len(protected['ids']) == 129
    protected_names = {repo.rsplit('/', 1)[-1] for repo in protected['repos']}
    paths, files = [], []
    for item in manifest['files']:
        path = Path(hf_hub_download(manifest['dataset_id'], item['path'], repo_type='dataset',
                    revision=manifest['revision'], cache_dir=args.cache, local_files_only=args.offline))
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if path.stat().st_size != item['bytes'] or digest != item['sha256']:
            raise ValueError('Pinned teacher shard integrity mismatch')
        paths.append((path, item['path']))
        files.append(dict(path=item['path'], bytes=item['bytes'], sha256=digest))
    rejected, examined, accepted = Counter(), 0, []
    prompt = args.system_prompt.read_text()
    for record, source_file in source_rows(paths):
        examined += 1
        reason = source_rejection(record, manifest['teacher'], manifest['reasoning_effort'], protected_names)
        if reason:
            rejected[reason] += 1
            continue
        messages = normalize_messages(record['messages'])
        if not messages:
            rejected['invalid_messages'] += 1
            continue
        text = issue_text(messages)
        source = dict(dataset_id=manifest['dataset_id'], revision=manifest['revision'],
                      record_id=record['trajectory_id'], repo=record['repo'],
                      instance_id=record['instance_id'], task_text=text, license=record['license'],
                      source_file=source_file, teacher=manifest['teacher'],
                      reasoning_effort=manifest['reasoning_effort'], resolved=True)
        episode = dict(source=source, axes=axes(text, messages), messages=messages)
        reason = rejection_reason(episode, protected)
        if reason:
            rejected['admission:' + reason] += 1
            continue
        try:
            converted = convert_episode(episode, prompt)
        except ValueError as error:
            rejected['conversion:' + str(error)] += 1
            continue
        calls = sum(len(message.get('tool_calls', [])) for message in converted['messages'])
        if calls > 100:
            rejected['over_100_tool_calls'] += 1
            continue
        reason = rejection_reason(converted, protected)
        if reason:
            rejected['converted_admission:' + reason] += 1
            continue
        accepted.append(converted)
    accepted.sort(key=lambda row: stable_key(row['source']['record_id'], args.seed))
    unique, duplicates = unique_tasks(accepted)
    selected = unique[:args.max_tasks]
    train, validation, admission = admit_records(selected, protected,
        validation_fraction=args.validation_fraction, seed=args.seed)
    if not train or not validation:
        raise ValueError('Corpus must contain nonempty repository-disjoint train and validation sets')
    assert not ({normalized_repo(row['source']['repo']) for row in train} &
                {normalized_repo(row['source']['repo']) for row in validation})
    args.output.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output / 'train.jsonl', train)
    write_jsonl(args.output / 'validation.jsonl', validation)
    report = dict(manifest=manifest, files=files, examined=examined,
                  rejected=dict(sorted(rejected.items())), converted=len(accepted),
                  unique_source_tasks=len(unique), duplicate_task_trajectories=duplicates,
                  selected_tasks=len(selected), admission=admission,
                  protected_task_ids_sha256=hashlib.sha256(ids_path.read_bytes()).hexdigest(),
                  system_prompt_sha256=hashlib.sha256(args.system_prompt.read_bytes()).hexdigest(),
                  output_sha256={name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                                 for name in ['train.jsonl', 'validation.jsonl']},
                  interpretation='Historical teacher observations; published resolution labels, no local replay. No reference metadata or teacher reasoning fields are copied. External repository-disjoint validation only.')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ['examined', 'converted', 'unique_source_tasks',
                                                 'selected_tasks', 'admission', 'rejected']}))


if __name__ == '__main__':
    main()
