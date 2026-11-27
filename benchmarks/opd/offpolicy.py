"""Teacher trajectories as off-policy training sequences for the student (`run.py --lmbda` below 1).

GKD (Agarwal et al.; Hugging Face's GOLD write-up) mixes the on-policy loss on student samples with a loss on
sequences the student did not sample. Across tokenizers we cannot score the teacher's full distribution on
those sequences, so the off-policy term is the negative log-likelihood of the teacher's own turns (sequence-level
KD), each episode weighted 1 in total (token mean per episode, as `--episode-weighting 1` does on-policy).

Each recorded model call of a teacher episode (`provider_logprobs.jsonl`: the OpenAI-format request the harness
sent and the response) is rendered with the student's chat template exactly as the student server renders its
own requests: tool-call arguments as objects, text content as a list of text parts (vLLM's form, which changes
the system-prompt spacing) and the student's tool declarations and template switches. Teacher reasoning is
dropped (the student runs without thinking); only the visible content and tool calls are targets. A call whose
rendering is not a strict extension of its prompt, or that exceeds the student's context, is skipped.

Build (CPU):
  python benchmarks/opd/offpolicy.py --episodes DIR [DIR ...] --quarantine Q.json [...] \\
      --student-request EPISODE/provider_logprobs.jsonl.gz --exclude EVAL.json --output OUT
Only episodes that resolved their task and are `trusted` in a trace_quarantine.py report are used.
"""
import argparse
import copy
from collections import Counter
import gzip
import json
from pathlib import Path

STUDENT = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
KEYS = ('role', 'content', 'tool_calls', 'tool_call_id', 'name')


def student_view(messages):
    """Messages as the student server's template sees them (see the module docstring)."""
    out = []
    for message in copy.deepcopy(messages):
        message = {k: v for k, v in message.items() if k in KEYS and v is not None or k == 'content'}
        for call in message.get('tool_calls') or []:
            call = call.get('function', call)
            arguments = call.get('arguments')
            if isinstance(arguments, str):
                call['arguments'] = json.loads(arguments) if arguments.strip() else {}
        if isinstance(message.get('content'), str):
            message['content'] = [dict(type='text', text=message['content'])]
        if message.get('tool_calls'):
            message['tool_calls'] = [dict(id=c.get('id'), type='function',
                                          function=dict(name=c['function']['name'], arguments=c['function']['arguments']))
                                     for c in message['tool_calls']]
        out.append(message)
    return out


def render(tokenizer, messages, tools, template_kwargs, generation_prompt):
    text = tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=generation_prompt,
                                         tokenize=False, **template_kwargs)
    return tokenizer(text, add_special_tokens=False)['input_ids']


def read_rows(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + '.gz').exists():
        path = Path(str(path) + '.gz')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def build_episode(episode, tokenizer, tools, template_kwargs, max_tokens=32768):
    """Sequences of one teacher episode: [dict(input_ids, turns=[dict(start, stop, weight)])] and statistics."""
    calls, reasons = [], Counter()
    for row in read_rows(Path(episode) / 'provider_logprobs.jsonl'):
        response = row.get('response') or {}
        if not response.get('choices'):
            reasons['no_response'] += 1
            continue
        request = row['request']
        target = student_view([response['choices'][0]['message']])[0]
        target['role'] = 'assistant'
        if not target.get('tool_calls') and not any((p.get('text') or '').strip() for p in target.get('content') or []):
            reasons['empty_turn'] += 1
            continue
        history = student_view(request['messages'])
        declared = tools if request.get('tools') else None  # Compaction summaries are requested without tools.
        prompt = render(tokenizer, history, declared, template_kwargs, True)
        full = render(tokenizer, history + [target], declared, template_kwargs, False)
        if full[:len(prompt)] != prompt or len(full) == len(prompt):
            reasons['not_an_extension'] += 1
            continue
        if len(full) > max_tokens:
            reasons['over_context'] += 1
            continue
        calls.append((prompt, full[len(prompt):]))
    return sequences_of(calls, reasons)


def build_own_episode(episode, max_tokens=32768):
    """Sequences of one of the student's own episodes, from the token IDs its server recorded: exactly what was
    served, nothing rendered again. A turn cut off at the output limit is not a target."""
    calls, reasons = [], Counter()
    for row in read_rows(Path(episode) / 'provider_logprobs.jsonl'):
        response = row.get('response') or {}
        choice = (response.get('choices') or [None])[0]
        if not choice:
            reasons['no_response'] += 1
            continue
        fields = choice.get('provider_specific_fields') or {}
        prompt = response.get('prompt_token_ids') or fields.get('prompt_token_ids')
        output = choice.get('token_ids') or fields.get('token_ids')
        if not prompt or not output:
            reasons['missing_token_ids'] += 1
        elif choice.get('finish_reason') == 'length':
            reasons['cut_off'] += 1
        elif len(prompt) + len(output) > max_tokens:
            reasons['over_context'] += 1
        else:
            calls.append((prompt, output))
    return sequences_of(calls, reasons)


def sequences_of(calls, reasons):
    sequences = []  # A call whose prompt extends an earlier sequence continues it (shared history computed once).
    for prompt, output in calls:
        match = max((s for s in sequences if len(s['input_ids']) <= len(prompt) and prompt[:len(s['input_ids'])] == s['input_ids']),
                    key=lambda s: len(s['input_ids']), default=None)
        if match is None:
            match = dict(input_ids=[], turns=[])
            sequences.append(match)
        match['input_ids'] = prompt + output
        match['turns'].append(dict(start=len(prompt), stop=len(prompt) + len(output)))
    targets = sum(t['stop'] - t['start'] for s in sequences for t in s['turns'])
    for s in sequences:
        for t in s['turns']:
            t['weight'] = 1 / targets
    return dict(sequences=sequences, stats=dict(calls=len(calls), excluded=dict(reasons), target_tokens=targets,
                                                context_tokens=sum(len(s['input_ids']) for s in sequences)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--episodes', type=Path, nargs='+', required=True, help='Directories of <task>__<rollout> episodes')
    parser.add_argument('--quarantine', type=Path, nargs='+', required=True, help='trace_quarantine.py reports')
    parser.add_argument('--student-request', type=Path, required=True,
                        help="A student episode's provider_logprobs.jsonl(.gz): its tools and template switches")
    parser.add_argument('--exclude', type=Path, nargs='*', default=[], help='JSON lists of task IDs never to train on')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(STUDENT))
    sample = read_rows(args.student_request)[0]['request']
    tools = sample['tools']
    template_kwargs = (sample['parameters'].get('extra_body') or {}).get('chat_template_kwargs') or {}
    excluded = {t for path in args.exclude for t in json.loads(path.read_text())}
    trusted = set()
    for path in args.quarantine:
        episodes = json.loads(path.read_text())['episodes']
        for e in (episodes.values() if isinstance(episodes, dict) else episodes):
            if e['trusted'] and e['resolved'] and e['instance_id'] not in excluded:
                trusted.add((e['instance_id'], int(e['rollout'])))
    args.output.mkdir(parents=True, exist_ok=False)
    index, totals = [], Counter()
    for root in args.episodes:
        for episode in sorted(root.iterdir()):
            task, _, rollout = episode.name.rpartition('__r')
            if (task, int(rollout or 0)) not in trusted:
                continue
            built = build_episode(episode, tokenizer, tools, template_kwargs)
            totals.update(built['stats']['excluded'])
            if not built['sequences']:
                continue
            out = args.output / f'{root.parent.parent.name}__{episode.name}.json'
            out.write_text(json.dumps(dict(sequences=built['sequences'], source=str(episode))))
            index.append(dict(path=str(out), task=task, source=str(episode), **{k: v for k, v in built['stats'].items()
                                                                                  if k != 'excluded'}))
    (args.output / 'index.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in index))
    report = dict(episodes=len(index), tasks=len({r['task'] for r in index}), excluded_calls=dict(totals),
                  target_tokens=sum(r['target_tokens'] for r in index), context_tokens=sum(r['context_tokens'] for r in index),
                  tools=[t['function']['name'] for t in tools], template_kwargs=template_kwargs,
                  excluded_tasks=sorted(excluded))
    (args.output / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
