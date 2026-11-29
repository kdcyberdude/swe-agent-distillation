"""Teacher trajectories as off-policy training sequences for the student (`run.py --lmbda` below 1).

GKD (Agarwal et al.; Hugging Face's GOLD write-up) mixes the on-policy loss on student samples with a loss on
sequences the student did not sample. Across tokenizers we cannot score the teacher's full distribution on
those sequences, so the off-policy term is the negative log-likelihood of the teacher's own turns (sequence-level
KD), each episode weighted 1 in total (token mean per episode, as `--episode-weighting 1` does on-policy).

Each recorded model call of a teacher episode (`provider_logprobs.jsonl`: the OpenAI-format request the harness
sent and the response) is rendered with the student's chat template exactly as the student server renders its
own requests: tool-call arguments as objects, text content as a list of text parts (vLLM's form, which changes
the system-prompt spacing) and the student's tool declarations and template switches. Without `thinking` the
teacher's reasoning is dropped and only the visible content and tool calls are targets (r9-r12; the student
does write a thought section before most of its calls, so such targets teach it to stop). With `thinking`
(`--thinking`, `run.py --teacher-thinking 1`) the reasoning stays, in the history and in the target, as the
student's template renders its own: everything the teacher wrote is a target. `skip_first` gives the first
recorded call (the setup script prompt c136 mandates) no weight. A call whose rendering is not a strict
extension of its prompt, or that exceeds the student's context, is skipped.

`build_corrections` (`run.py --corrections`) builds the same kind of sequence from a student episode: the prompt
of a call the student made, followed by the turn the teacher gives when asked the same request.

Build (CPU):
  python benchmarks/opd/offpolicy.py --episodes DIR [DIR ...] --quarantine Q.json [...] \\
      --student-request EPISODE/provider_logprobs.jsonl.gz --exclude EVAL.json --output OUT
Only episodes that resolved their task and are `trusted` in a trace_quarantine.py report are used.
"""
import argparse
import copy
import re
from collections import Counter
import gzip
import json
from pathlib import Path

STUDENT = Path('/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct')
KEYS = ('role', 'content', 'tool_calls', 'tool_call_id', 'name')
OPENER = '<|tool_call>'  # The student's token that opens a tool call.
NOTE_CLOSE = ('\n', '<channel|>')  # How the student's template ends a note: a newline, then this token.
# A run_command that writes a file. The teacher changes files this way (845 such calls against 30 edit_file calls
# in 120 solved episodes); the student solves with edit_file (26% of its edit_file-only episodes, 1 of 25 with
# shell edits only, r14-r18). `shell_edits=False` keeps such a turn's thinking as the target and leaves the call out.
SHELL_EDIT = re.compile(
    r"sed\s+-i|perl\s+-[a-z0-9]*i|\bgit\s+apply\b|\bpatch\s+-p|cat\s*>+\s*\S|tee\s+(-a\s+)?\S+\s*<<|write_text\(|\.write\("
    r"|open\([^)]*['\"][wa]\+?\\?['\"]|>\s*[\w./-]+\.(?:py|pyi|txt|cfg|toml|json|ya?ml|md|rst|ini)\b")


def shell_edit(message):
    return any(call['function']['name'] == 'run_command' and SHELL_EDIT.search(json.dumps(call['function']['arguments']))
               for call in message.get('tool_calls') or [])


def target_ids(tokenizer, history, target, tools, template_kwargs, prompt, shell_edits):
    """The target turn's token IDs after `prompt`, or a reason string. A turn that writes a file through
    run_command is cut to what precedes the call (its thinking) when `shell_edits` is off."""
    full = render(tokenizer, history + [target], tools, template_kwargs, False)
    if full[:len(prompt)] != prompt or len(full) == len(prompt):
        return 'not_an_extension'
    output = full[len(prompt):]
    if not shell_edits and shell_edit(target):
        bare = render(tokenizer, history + [{k: v for k, v in target.items() if k != 'tool_calls'}], tools,
                      template_kwargs, False)[len(prompt):]
        same = next((i for i, (a, b) in enumerate(zip(output, bare)) if a != b), min(len(output), len(bare)))
        if not same:
            return 'shell_edit'
        output = output[:same]
    return output


def student_view(messages, keys=KEYS):
    """Messages as the student server's template sees them (see the module docstring)."""
    out = []
    for message in copy.deepcopy(messages):
        message = {k: v for k, v in message.items() if k in keys and v is not None or k == 'content'}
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


def build_episode(episode, tokenizer, tools, template_kwargs, max_tokens=32768, thinking=False, skip_first=False,
                  shell_edits=True, free_opener=None, free_close=None):
    """Sequences of one teacher episode: [dict(input_ids, turns=[dict(start, stop, weight)])] and statistics."""
    calls, reasons = [], Counter()
    keys = KEYS + ('reasoning_content',) if thinking else KEYS
    for row in read_rows(Path(episode) / 'provider_logprobs.jsonl'):
        response = row.get('response') or {}
        if not response.get('choices'):
            reasons['no_response'] += 1
            continue
        request = row['request']
        target = student_view([response['choices'][0]['message']], keys)[0]
        target['role'] = 'assistant'
        if not target.get('tool_calls') and not any((p.get('text') or '').strip() for p in target.get('content') or []):
            reasons['empty_turn'] += 1
            continue
        history = student_view(request['messages'], keys)
        declared = tools if request.get('tools') else None  # Compaction summaries are requested without tools.
        prompt = render(tokenizer, history, declared, template_kwargs, True)
        output = target_ids(tokenizer, history, target, declared, template_kwargs, prompt, shell_edits)
        if isinstance(output, str):
            reasons[output] += 1
            continue
        if len(prompt) + len(output) > max_tokens:
            reasons['over_context'] += 1
            continue
        calls.append((prompt, output))
    return sequences_of(calls, reasons, skip_first, free_opener, free_close)


def build_own_episode(episode, max_tokens=32768, skip_first=False):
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
    return sequences_of(calls, reasons, skip_first)


def pick_calls(rows, count):
    """Indices of up to `count` recorded calls, spread evenly over those whose response called a tool; never call 0
    (the first turn is a setup script the prompt mandates)."""
    usable = [i for i, row in enumerate(rows) if i and (
        ((row.get('response') or {}).get('choices') or [{}])[0].get('message') or {}).get('tool_calls')]
    return usable if len(usable) <= count else [usable[(2 * i + 1) * len(usable) // (2 * count)] for i in range(count)]


def correction(row, reply, tokenizer, max_tokens=32768, shell_edits=True):
    """One recorded student call with the teacher's `reply` to the same request as its target: (prompt IDs, target
    IDs, 'prompt_recorded' or 'prompt_rendered'), or the reason it is skipped. The history keeps the student's own
    thinking, as its server rendered it (the template shows it for the turns after the last user message); the
    target keeps the teacher's thinking too (a target without it trains the student to stop thinking). The rendered prompt is the recorded
    prompt_token_ids when both are equal ('prompt_recorded': the state the student was in, token for token)."""
    request, response = row['request'], row['response']
    try:
        target = student_view([reply], KEYS + ('reasoning_content',))[0]
    except ValueError:  # Tool-call arguments that are not JSON.
        return 'bad_arguments'
    target['role'] = 'assistant'
    if not target.get('tool_calls') and not any((p.get('text') or '').strip() for p in target.get('content') or []):
        return 'empty_turn'
    history = student_view(request['messages'], KEYS + ('reasoning_content',))
    tools = request.get('tools') or None
    template_kwargs = ((request.get('parameters') or {}).get('extra_body') or {}).get('chat_template_kwargs') or {}
    prompt = render(tokenizer, history, tools, template_kwargs, True)
    output = target_ids(tokenizer, history, target, tools, template_kwargs, prompt, shell_edits)
    if isinstance(output, str):
        return output
    if len(prompt) + len(output) > max_tokens:
        return 'over_context'
    recorded = response.get('prompt_token_ids') or (
        response['choices'][0].get('provider_specific_fields') or {}).get('prompt_token_ids')
    return prompt, output, 'prompt_recorded' if recorded == prompt else 'prompt_rendered'


def build_corrections(episode, tokenizer, ask, count=4, max_tokens=32768, shell_edits=True, free_opener=None,
                      free_close=None):
    """Teacher corrections of one student episode (`run.py --corrections`): at `pick_calls` states the student
    visited, `ask(request)` returns the teacher's own next turn (a chat-completion choice) and the student's
    prompt followed by that turn is one sequence with one target turn. The episode's corrections weigh 1 in total.
    `calls` lists, per built correction, the teacher's reply and whether its tool calls differ from the student's."""
    rows = read_rows(Path(episode) / 'provider_logprobs.jsonl')
    made = lambda message: [(c['function']['name'], c['function']['arguments'])
                            for c in student_view([message])[0].get('tool_calls') or []]
    picked, pairs, calls, reasons, prompts = pick_calls(rows, count), [], [], Counter(), Counter()
    for index in picked:
        try:
            choice = ask(rows[index]['request'])
        except (OSError, KeyError, ValueError):  # Refused or failed (a prompt over its context, a timeout, no choice).
            reasons['teacher_error'] += 1
            continue
        built = 'cut_off' if choice.get('finish_reason') == 'length' else correction(
            rows[index], choice['message'], tokenizer, max_tokens, shell_edits)
        if isinstance(built, str):
            reasons[built] += 1
            continue
        mine, theirs = made(rows[index]['response']['choices'][0]['message']), made(choice['message'])
        pairs.append(built[:2])
        prompts[built[2]] += 1
        calls.append(dict(call=index, reply=choice['message'], target_tokens=len(built[1]),
                          tool_name_differs=[m[0] for m in mine] != [t[0] for t in theirs], arguments_differ=mine != theirs))
    built = sequences_of(pairs, reasons, free_opener=free_opener, free_close=free_close)
    built['stats'].update(requested=len(picked), **{k: prompts[k] for k in ('prompt_recorded', 'prompt_rendered')},
                          tool_name_differs=sum(c['tool_name_differs'] for c in calls),
                          arguments_differ=sum(c['arguments_differ'] for c in calls))
    return dict(built, calls=calls)


def note_ids(tokenizer):
    """`free_opener` and `free_close` of `sequences_of` for the student's tokenizer."""
    return dict(free_opener=tokenizer.convert_tokens_to_ids(OPENER),
                free_close=tuple(tokenizer.convert_tokens_to_ids(t) for t in NOTE_CLOSE))


def sequences_of(calls, reasons, skip_first=False, free_opener=None, free_close=None):
    """free_opener: the ID of the token that opens a tool call (`OPENER`). A target that begins with it is a call
    with no note before it; the opener is then context and the target starts after it. The teacher writes no note
    before 39% of its calls (3,215 of 8,264 in verified7), the student before 6%: with a loss on that first token
    the student is trained to skip its own note (r22: 94% -> 90% of its calls with a note in three updates).
    free_close: (newline ID, note-close ID). The token that ends a note, and a newline right before it, are context
    too: the teacher's notes are short (median 317 characters, the student's 534), and a loss on where a note ends
    trains the student to stop thinking early (r22 groups 0-4: mean note 1,006 -> 449 characters, calls with a
    note 94% -> 80%, solved 7 of 16 -> 2 of 15). What the teacher wrote in the note stays a target."""
    sequences = []  # A call whose prompt extends an earlier sequence continues it (shared history computed once).
    for number, (prompt, output) in enumerate(calls):
        match = max((s for s in sequences if len(s['input_ids']) <= len(prompt) and prompt[:len(s['input_ids'])] == s['input_ids']),
                    key=lambda s: len(s['input_ids']), default=None)
        if match is None:
            match = dict(input_ids=[], turns=[])
            sequences.append(match)
        match['input_ids'] = prompt + output
        if not (skip_first and number == 0):  # The mandated setup turn is context only.
            skip = {0} if free_opener is not None and len(output) > 1 and output[0] == free_opener else set()
            if free_close is not None and free_close[1] in output:
                close = output.index(free_close[1])
                skip |= {close} | ({close - 1} if close and output[close - 1] == free_close[0] else set())
            low = 0
            for cut in sorted(skip) + [len(output)]:  # The target, without the skipped positions.
                if cut > low:
                    match['turns'].append(dict(start=len(prompt) + low, stop=len(prompt) + cut))
                low = cut + 1
    sequences = [s for s in sequences if s['turns']]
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
    parser.add_argument('--thinking', action='store_true', help="Keep the teacher's reasoning in history and targets")
    parser.add_argument('--skip-first', action='store_true', help='No weight on the first recorded call of an episode')
    parser.add_argument('--note-free', action='store_true',
                        help='No loss on the token that opens a call the teacher made without a note, nor on the '
                             'end of a note')
    parser.add_argument('--no-shell-edits', action='store_true',
                        help='A turn that writes a file through run_command: only its thinking is a target')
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
            built = build_episode(episode, tokenizer, tools, template_kwargs, thinking=args.thinking,
                                  skip_first=args.skip_first, shell_edits=not args.no_shell_edits,
                                  **(note_ids(tokenizer) if args.note_free else {}))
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
