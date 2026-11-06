"""Tokenize admitted ADK episodes with real tools and complete-prefix masks."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from admission import protected_index, rejection_reason
from prepare_windows import chosen_assistant_indexes, make_window


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['corpus', 'tokenizer', 'tools', 'repository-root', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--windows-per-episode', type=int, default=8)
    parser.add_argument('--max-tokens', type=int, default=32768)
    args = parser.parse_args()
    if not 0 < args.max_tokens <= 32768 or args.windows_per_episode <= 0:
        parser.error('Invalid token or window count')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be new or empty')
    ids = args.repository_root / 'benchmarks/task_ids.json'
    tasks = args.repository_root / 'data/tasks.jsonl'
    protected = protected_index((json.loads(line) for line in tasks.open() if line.strip()),
                                json.loads(ids.read_text()))
    assert len(protected['ids']) == 129
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tools = json.loads(args.tools.read_text())
    names = [tool['function']['name'] for tool in tools]
    if set(names) != {'run_command', 'read_file', 'edit_file', 'write_file', 'get_status', 'submit_patch'}:
        raise ValueError('Tool declarations must match the selected workflow')
    template_kwargs = dict(tools=tools, enable_thinking=True)
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {}
    for split in ['train', 'validation']:
        source = args.corpus / (split + '.jsonl')
        destination = args.output / (split + '.jsonl')
        counts, lengths, target_lengths = Counter(), [], []
        with source.open() as stream, destination.open('w') as output:
            for line in stream:
                if not line.strip():
                    continue
                episode = json.loads(line)
                reason = rejection_reason(episode, protected)
                if reason:
                    raise ValueError('Holdout gate rejected input: ' + reason)
                counts['episodes'] += 1
                for index in chosen_assistant_indexes(episode['messages'], args.windows_per_episode):
                    window = make_window(tokenizer, episode, index, args.max_tokens,
                                         template_kwargs=template_kwargs, allow_history_drop=False,
                                         align_inference_prefix=True)
                    if window is None:
                        counts['rejected_oversize_or_prefix_mismatch'] += 1
                        continue
                    if window['target_tokens'] > 8192:
                        counts['rejected_output_over_8192'] += 1
                        continue
                    text = window['rendered_text']
                    input_ids = tokenizer(text, add_special_tokens=False)['input_ids']
                    assert len(input_ids) == window['token_count'] and window['history_messages_dropped'] == 0
                    row = {key: window[key] for key in ['source', 'axes', 'loss_start', 'token_count',
                                                       'target_tokens', 'target_turn_index', 'history_messages_dropped']}
                    row.update(input_ids=input_ids, rendered_sha256=hashlib.sha256(text.encode()).hexdigest(),
                               serialization_version='adk-native-prefix-v2',
                               label_mask_sha256=hashlib.sha256(json.dumps(
                                   [-100] * row['loss_start'] + input_ids[row['loss_start']:],
                                   separators=(',', ':')).encode()).hexdigest())
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                    counts['windows'] += 1
                    calls = window['messages'][-1]['tool_calls']
                    counts['target:' + calls[0]['function']['name']] += 1
                    lengths.append(row['token_count'])
                    target_lengths.append(row['target_tokens'])
                if counts['episodes'] % 50 == 0:
                    print(json.dumps(dict(split=split, **counts)), flush=True)
        if not lengths:
            raise ValueError('No eligible complete-prefix windows for ' + split)
        reports[split] = dict(counts=counts, full_tokens=sum(lengths), supervised_tokens=sum(target_lengths),
                              max_tokens=max(lengths), median_tokens=statistics.median(lengths),
                              input_sha256=sha(source), output_sha256=sha(destination))
    report = dict(splits=reports, max_context=args.max_tokens, max_output_tokens=8192,
                  tools=names, tools_sha256=sha(args.tools), enable_thinking=True,
                  tokenizer_sha256={name: sha(args.tokenizer / name) for name in
                                    ['config.json', 'tokenizer_config.json', 'tokenizer.json', 'chat_template.jinja']},
                  protected_task_ids_sha256=sha(ids), history_dropping=False,
                  serialization_version='adk-native-prefix-v2',
                  continuation_policy='Exact add_generation_prompt prefix; empty thought closure before actions; no teacher reasoning.',
                  interpretation='Assistant action supervision only. Historical observations are conditioning; no teacher reasoning/reference patches. No local trajectory replay or accuracy claim.')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
