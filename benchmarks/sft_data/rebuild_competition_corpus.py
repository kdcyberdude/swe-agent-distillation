"""Rehydrate the selected cohort from immutable published shards, with reasoning.

No trace commands execute. Selection, task labels and repository splits come
from the previously admitted cohort; reference/model-patch columns are not read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from admission import external_rejection_reason, normalized_repo, protected_index, write_jsonl
from adk_distillation import VERSION, convert_episode
from build_multiteacher import fenced_messages, records
from build_seed import normalize_messages


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def identity(source):
    return source['dataset_id'], source['source_file'], source['record_id']


def restore(selected, record, item, prompt, protected):
    source = deepcopy(selected['source'])
    if source['revision'] != item['revision'] or source['source_sha256'] != item['sha256']:
        raise ValueError('selected provenance differs from pinned shard')
    for key in ('protocol_conversion_version', 'original_messages_sha256', 'original_source_resolved',
                'native_submission_normalization', 'submission_cleanup_action_index',
                'submission_cleanup_original_command_sha256', 'post_submission_tail', 'verification'):
        source.pop(key, None)
    messages = (normalize_messages(record['messages'], preserve_reasoning=True)
                if item['protocol'] == 'nvidia-mini-bash'
                else fenced_messages(record['messages'], preserve_reasoning=True))
    if not messages:
        raise ValueError('unsupported published message fields')
    source['raw_messages_sha256'] = hashlib.sha256(json.dumps(record['messages'],
        sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    candidate = dict(source=source, axes=deepcopy(selected['axes']), messages=messages)
    reason = external_rejection_reason(candidate, protected)
    if reason:
        raise ValueError('restored admission: ' + reason)
    converted = convert_episode(candidate, prompt)
    reason = external_rejection_reason(converted, protected)
    if reason:
        raise ValueError('converted admission: ' + reason)
    return converted


def build(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('require a new output directory')
    protected = protected_index((json.loads(line) for line in
        (args.repository_root/'data/tasks.jsonl').open() if line.strip()),
        json.loads((args.repository_root/'benchmarks/task_ids.json').read_text()))
    if len(protected['ids']) != 129:
        raise ValueError('expected canonical 129-task exclusions')
    selected, order, split_repos = {}, {}, {}
    for split in ('train', 'validation'):
        rows = [json.loads(line) for line in (args.selected/(split+'.jsonl')).open() if line.strip()]
        order[split] = [identity(r['source']) for r in rows]
        split_repos[split] = {normalized_repo(r['source']['repo']) for r in rows}
        for row in rows:
            key = identity(row['source'])
            if key in selected:
                raise ValueError('duplicate selected source identity')
            selected[key] = row
    if split_repos['train'] & split_repos['validation']:
        raise ValueError('selected repository splits overlap')
    prompt = args.system_prompt.read_text()
    manifest = json.loads(args.manifest.read_text())
    restored, rejected, matched = {}, [], set()
    for item in manifest:
        path = args.downloads/item['local_name']
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('source integrity mismatch: '+str(path))
        for record in records(path, item['protocol']):
            record_id = (record['trajectory_id'] if item['protocol'] == 'nvidia-mini-bash' else
                hashlib.sha256(json.dumps(record['messages'], sort_keys=True).encode()).hexdigest())
            key = item['dataset_id'], item['path'], record_id
            if key not in selected:
                continue
            if key in matched:
                raise ValueError('ambiguous raw source identity')
            matched.add(key)
            try:
                restored[key] = restore(selected[key], record, item, prompt, protected)
            except ValueError as error:
                rejected.append(dict(source=selected[key]['source'], error=str(error)))
        print(json.dumps(dict(shard=item['local_name'],matched=len(matched),restored=len(restored),
                              rejected=len(rejected))),flush=True)
    if matched != set(selected):
        raise ValueError(f'{len(set(selected)-matched)} selected traces missing from pinned sources')
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(protocol_conversion_version=VERSION, raw_manifest=manifest,
        code_sha256={name:sha(Path(__file__).with_name(name)) for name in
            ('rebuild_competition_corpus.py','adk_distillation.py','build_seed.py','build_multiteacher.py','admission.py')},
        selected_sha256={s:sha(args.selected/(s+'.jsonl')) for s in order},
        system_prompt_sha256=sha(args.system_prompt), protected_ids_sha256=sha(args.repository_root/'benchmarks/task_ids.json'),
        selected=len(selected),matched=len(matched),restored=len(restored),rejected=rejected,
        channel_mapping='published reasoning then visible pre-action prose -> Gemma reasoning_content; provenance per span',
        verification='publisher success; historical tool observations; no task commands reexecuted',splits={})
    for split, keys in order.items():
        rows = [restored[k] for k in keys if k in restored]
        write_jsonl(args.output/(split+'.jsonl'), rows)
        counts = Counter()
        for row in rows:
            for message in row['messages']:
                counts[message['role']+'_messages'] += 1
                for span in message.get('reasoning_provenance',[]):
                    counts[span['kind']+'_spans'] += 1
                    counts[span['kind']+'_chars'] += span['end']-span['start']
        report['splits'][split] = dict(tasks=len(rows),counts=counts,
            teachers=Counter(r['source']['teacher'] for r in rows),families=Counter(r['axes']['family'] for r in rows),
            repositories=len({normalized_repo(r['source']['repo']) for r in rows}),sha256=sha(args.output/(split+'.jsonl')))
    (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('selected','matched','restored','splits')}),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('selected','manifest','downloads','system-prompt','repository-root','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    build(parser.parse_args())


if __name__ == '__main__':
    main()
