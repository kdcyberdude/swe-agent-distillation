"""Build a source-pinned, repository-disjoint external ADK corpus."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil

from admission import admit_records, normalized_repo, protected_index, external_rejection_reason, write_jsonl
from adk_distillation import SENTINEL, convert_episode, native_task_text
from build_seed import axes, issue_text, normalize_messages, stable_key


def fenced_messages(messages, *, preserve_reasoning=False):
    """Parse the published mini-SWE text protocol without executing its commands."""
    result = []
    for i, message in enumerate(messages):
        role, text = message['role'], message['content']
        if i < 2:
            if role != ('system' if i == 0 else 'user'):
                raise ValueError('missing source system/user envelope')
            result.append(dict(role=role, content=text))
        elif role == 'assistant':
            blocks = list(re.finditer(r'```(?:bash|sh)\s*\n(.*?)```', text, re.S))
            if len(blocks) != 1 or text.count('```') != 2 or text[blocks[0].end():].strip():
                raise ValueError('expected exactly one fenced bash action')
            command = blocks[0].group(1).strip()
            terminal = rf'echo {SENTINEL} && git add -A && git diff --cached'
            if command == terminal:
                command = 'echo ' + SENTINEL
            prefix = text[:blocks[0].start()]
            result.append(dict(role='assistant', content=prefix if preserve_reasoning else prefix.strip(),
                tool_calls=[dict(id=f'fenced-{i}', type='function',
                                 function=dict(name='bash', arguments=dict(command=command)))]))
            if preserve_reasoning:
                for field in ('reasoning', 'reasoning_content'):
                    if message.get(field):
                        result[-1][field] = message[field]
        elif role == 'user':
            match = re.fullmatch(r'<returncode>(-?\d+)</returncode>\s*<output>\n?(.*?)</output>\s*', text, re.S)
            if not match or not result[-1].get('tool_calls'):
                raise ValueError('ambiguous historical observation')
            result.append(dict(role='tool', tool_call_id=result[-1]['tool_calls'][0]['id'], name='bash',
                content=json.dumps(dict(returncode=int(match.group(1)), output=match.group(2)))))
        else:
            raise ValueError('unsupported source role')
    return result


def records(path, protocol):
    import pyarrow.parquet as pq
    if protocol == 'nvidia-mini-bash':
        columns = ['instance_id', 'repo', 'license', 'language', 'trajectory_id', 'messages',
                   'resolved', 'metadata.teacher_model']
    elif protocol == 'mini-fenced-bash':
        columns = ['instance_id', 'messages', 'model', 'verified']
    elif protocol == 'jetbrains-mini-bash':
        columns = ['instance_id', 'messages', 'selected_models', 'resolved', 'exit_status']
    else:
        raise ValueError('unsupported source protocol')
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'downloads', 'repository-root', 'system-prompt', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--max-tasks', type=int, default=2400)
    args = parser.parse_args()
    if args.max_tasks < 2 or (args.output.exists() and any(args.output.iterdir())):
        parser.error('require at least two tasks and a new output directory')
    protected = protected_index((json.loads(line) for line in
        (args.repository_root/'data/tasks.jsonl').open() if line.strip()),
        json.loads((args.repository_root/'benchmarks/task_ids.json').read_text()))
    if len(protected['ids']) != 129:
        raise ValueError('expected canonical 129-task exclusions')
    manifest = json.loads(args.manifest.read_text())
    prompt = args.system_prompt.read_text()
    rejected, counts, admitted = Counter(), Counter(), []
    allowed_teachers = {'Qwen3.6-27B', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next'}
    args.downloads.mkdir(parents=True,exist_ok=True)
    for item in manifest:
        path = args.downloads / item['local_name']
        if not path.exists():
            from huggingface_hub import hf_hub_download
            cached = hf_hub_download(item['dataset_id'],item['path'],repo_type='dataset',
                revision=item['revision'],cache_dir=args.downloads/'hf-cache',token=False)
            shutil.copyfile(cached,path)
        with path.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if sha != item['sha256'] or path.stat().st_size != item['bytes']:
            raise ValueError('source integrity mismatch: ' + item['path'])
        for record in records(path, item['protocol']):
            counts['examined'] += 1
            try:
                selected_models = None
                if item['protocol'] == 'nvidia-mini-bash':
                    if record['resolved'] != 1 or record['language'] != 'python':
                        raise ValueError('not published successful Python')
                    if record['license'].casefold() not in {'mit', 'apache-2.0', 'bsd-2-clause', 'bsd-3-clause'}:
                        raise ValueError('repository license')
                    teacher = record['metadata']['teacher_model']
                    if teacher['name'] not in allowed_teachers:
                        raise ValueError('unlisted teacher')
                    messages = normalize_messages(record['messages'])
                    repo, record_id = record['repo'], record['trajectory_id']
                    license_scope = 'repository'
                    license_name = record['license']
                elif item['protocol'] in {'mini-fenced-bash','jetbrains-mini-bash'}:
                    if item['protocol'] == 'mini-fenced-bash':
                        if record['verified'] is not True or record['model'] != 'qwen3-coder-30b':
                            raise ValueError('not published verified Qwen3-Coder')
                        teacher = dict(name='Qwen3-Coder-30B-A3B', reasoning_effort=None)
                    else:
                        selected_models = record['selected_models']
                        if (record['resolved'] is not True or record['exit_status'] != 'Submitted'
                            or not selected_models or not set(selected_models)<={'gpt-5.2','gpt-5-mini'}):
                            raise ValueError('not published resolved GPT router')
                        if len(selected_models) != sum(m['role']=='assistant' for m in record['messages']):
                            raise ValueError('router teacher/action count mismatch')
                        teacher = dict(name='GPT-5.2/GPT-5-mini router',reasoning_effort=None)
                    identity = re.fullmatch(r'(.+?)__(.+)\.([a-f0-9]{8,40})\.(.+)', record['instance_id'])
                    if not identity:
                        raise ValueError('unknown repository identity')
                    repo = identity[1] + '/' + identity[2]
                    messages = fenced_messages(record['messages'])
                    record_id = hashlib.sha256(json.dumps(record['messages'], sort_keys=True).encode()).hexdigest()
                    license_name, license_scope = 'MIT', 'publisher_dataset_not_per_repository'
                else:
                    raise ValueError('unsupported source protocol')
                if not messages:
                    raise ValueError('invalid messages')
                task = native_task_text(issue_text(messages))
                source = dict(dataset_id=item['dataset_id'], revision=item['revision'], source_file=item['path'],
                    source_sha256=item['sha256'], record_id=record_id, repo=repo,
                    instance_id=record['instance_id'], task_text=task, license=license_name,
                    license_scope=license_scope, teacher=teacher['name'],
                    reasoning_effort=teacher.get('reasoning_effort'), resolved=True)
                if selected_models:
                    source['action_teacher_models'] = selected_models
                episode = dict(source=source, axes=axes(task, messages), messages=messages)
                reason = external_rejection_reason(episode, protected)
                if reason:
                    raise ValueError('admission:' + reason)
                converted = convert_episode(episode, prompt)
                reason = external_rejection_reason(converted, protected)
                if reason:
                    raise ValueError('converted admission:' + reason)
                if len([m for m in converted['messages'] if m['role'] == 'assistant']) > 200:
                    raise ValueError('over 200 tool calls')
                admitted.append(converted)
            except ValueError as error:
                rejected[str(error)] += 1
        print(json.dumps(dict(file=item['local_name'], admitted=len(admitted), **counts)), flush=True)
    buckets = defaultdict(list)
    for row in sorted(admitted, key=lambda r: stable_key(r['source']['record_id'], 42)):
        buckets[(row['axes']['family'], row['source']['teacher'])].append(row)
    selected, seen = [], set()
    while len(selected) < args.max_tasks and any(buckets.values()):
        for key in sorted(buckets):
            while buckets[key]:
                row = buckets[key].pop()
                identity = normalized_repo(row['source']['repo']), row['source']['instance_id']
                if identity not in seen:
                    seen.add(identity)
                    selected.append(row)
                    break
            if len(selected) == args.max_tasks:
                break
    train, validation, admission = admit_records(selected, protected, validation_fraction=.125, seed=42)
    if not train or not validation:
        raise ValueError('require nonempty repository-disjoint splits')
    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in [('train', train), ('validation', validation)]:
        write_jsonl(args.output / (split + '.jsonl'), rows)
    report = dict(manifest=manifest, counts=counts, rejected=rejected, converted=len(admitted),
        builder_source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ('build_multiteacher.py','adk_distillation.py','admission.py','build_seed.py')},
        system_prompt_sha256=hashlib.sha256(args.system_prompt.read_bytes()).hexdigest(),
        protected_ids_sha256=hashlib.sha256((args.repository_root/'benchmarks/task_ids.json').read_bytes()).hexdigest(),
        selected=len(selected), admission=admission,
        splits={name: dict(tasks=len(rows), teachers=Counter(r['source']['teacher'] for r in rows),
                    families=Counter(r['axes']['family'] for r in rows),
                    license_scopes=Counter(r['source']['license_scope'] for r in rows),
                    sha256=hashlib.sha256((args.output/(name+'.jsonl')).read_bytes()).hexdigest())
                for name, rows in [('train', train), ('validation', validation)]},
        verification='publisher success; neither original nor compacted trajectories locally replayed')
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('converted', 'selected', 'admission', 'splits')}), flush=True)


if __name__ == '__main__':
    main()
