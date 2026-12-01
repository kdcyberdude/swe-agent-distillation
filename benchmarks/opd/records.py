"""Turn one student episode's recorded model calls into teacher-scored training sequences.

Input: the episode's provider_logprobs.jsonl (every chat request and full response,
with the server's own prompt and output token IDs and sampled-token log-probabilities).
Output: token sequences holding the exact context the student saw, with one
supervised region per generated turn. Calls whose prompt extends an earlier
call's prompt plus output share one sequence, so shared history is computed once.
"""
from collections import Counter
import json
from pathlib import Path
import random
import re
import time
from urllib.error import HTTPError

from align import Unaligned, align_turn, canonical_message, teacher_message

MAX_SPAN_TOKENS = 64
# An absent value means the server default. run.py starts the student server with
# `--generation-config vllm`, whose defaults are temperature 1 and no filtering; the
# harness's compaction request sends no temperature at all.
RAW_SAMPLING = dict(temperature=(None, 1, 1.0), top_p=(None, 1, 1.0), top_k=(None, 0, -1), min_p=(None, 0, 0.0),
                    repetition_penalty=(None, 1, 1.0), presence_penalty=(None, 0, 0.0),
                    frequency_penalty=(None, 0, 0.0))


def read_calls(episode):
    """Recorded calls in request order, each with a `problem` when it cannot be trained on."""
    calls = []
    for index, line in enumerate((Path(episode) / 'provider_logprobs.jsonl').read_text().splitlines()):
        row = json.loads(line)
        call = dict(index=index, call_id=row['call_id'], request=row['request'], problem=None)
        response = row.get('response')
        if not response or not response.get('choices'):
            calls.append(dict(call, problem='no_response'))
            continue
        choice = response['choices'][0]
        fields = choice.get('provider_specific_fields') or {}
        output = choice.get('token_ids') or fields.get('token_ids')
        prompt = response.get('prompt_token_ids') or fields.get('prompt_token_ids')
        content = (choice.get('logprobs') or {}).get('content') or []
        call.update(prompt_ids=prompt, output_ids=output, behavior_logp=[item['logprob'] for item in content],
                    message=choice['message'], finish_reason=choice.get('finish_reason'), usage=response.get('usage'))
        parameters = row['request']['parameters']
        sampling = dict(parameters.get('extra_body') or {}, **{k: v for k, v in parameters.items() if k != 'extra_body'})
        if not prompt or not output or not all(type(t) is int for t in prompt + output):
            call['problem'] = 'missing_token_ids'
        elif len(call['behavior_logp']) != len(output):
            call['problem'] = 'logprob_count'
        elif any(sampling.get(key) not in allowed for key, allowed in RAW_SAMPLING.items()):
            call['problem'] = 'filtered_sampling'  # Recorded log-probabilities would not be the sampling policy's.
        calls.append(call)
    return calls


def chain(calls):
    """Group calls into sequences. Returns [(input_ids, [(call, start)])]."""
    sequences = []
    for call in calls:
        if call['problem'] in ('no_response', 'missing_token_ids'):
            continue
        prompt = call['prompt_ids']
        match = max((s for s in sequences if len(s[0]) <= len(prompt) and prompt[:len(s[0])] == s[0]),
                    key=lambda s: len(s[0]), default=None)
        if match is None:
            match = [None, []]
            sequences.append(match)
        match[0] = prompt + call['output_ids']
        match[1].append((call, len(prompt)))
    return sequences


def score_call(call, student_tokenizer, teacher, joint_opener=False, unsorted_args=False):
    """Alignment and teacher log-probabilities for one call, or raise Unaligned."""
    if call['problem']:
        raise Unaligned(call['problem'])
    messages, tools = call['request']['messages'], call['request'].get('tools')
    prefix = teacher.render(messages, tools)
    full = teacher.render(messages + [teacher_message(canonical_message(call['message']))], tools)
    if not full.startswith(prefix):
        raise Unaligned('teacher_prefix')
    tail = student_tokenizer.decode(call['prompt_ids'][-4:], skip_special_tokens=False)
    aligned = align_turn(student_tokenizer, teacher.tokenizer, call['output_ids'], call['prompt_ids'][-1:],
                         call['message'], in_thought=tail.endswith('<|channel>thought\n'),
                         natural_stop=call['finish_reason'] in ('stop', 'tool_calls'),
                         rendered_teacher=full[len(prefix):], joint_opener=joint_opener, unsorted_args=unsorted_args)
    prefix_ids = teacher.tokenizer(prefix, add_special_tokens=False)['input_ids']
    if len(prefix_ids) + len(aligned['teacher_ids']) > teacher.context_length:
        raise Unaligned('teacher_context_overflow')
    for attempt in range(3):  # A teacher server error drops this one turn, never the whole wave.
        try:
            teacher_logp = teacher.score(prefix_ids, aligned['teacher_ids'])
            break
        except HTTPError as error:
            if error.code < 500 or attempt == 2:
                raise Unaligned('teacher_error') from error
            time.sleep(5 * (attempt + 1))
    token_span, span_logp, weight = [], [], []
    for number, (s_lo, s_hi, t_lo, t_hi) in enumerate(aligned['spans']):
        token_span += [number] * (s_hi - s_lo)
        span_logp.append(sum(teacher_logp[t_lo:t_hi]))
        weight.append(float(max(s_hi - s_lo, t_hi - t_lo) <= MAX_SPAN_TOKENS))
    if aligned['order']:  # Arguments compared in sorted key order: back to the student's own token order.
        token_span = [number for _, number in sorted(zip(aligned['order'], token_span))]
    return dict(token_span=token_span, teacher_span_logp=span_logp, span_weight=weight,
                teacher_tokens=len(aligned['teacher_ids']), teacher_prompt_tokens=len(prefix_ids),
                end_scored=aligned['end_scored'], spans=aligned['spans'], think_tokens=aligned['think_tokens'])


def unscored_call(call):
    """A call's annotations without a teacher (run.py --distill 0): one span per token, the teacher log-probability
    set to the behaviour one, so the only advantage is the reward added by `reweight`."""
    if call['problem']:
        raise Unaligned(call['problem'])
    n = len(call['output_ids'])
    return dict(token_span=list(range(n)), teacher_span_logp=list(call['behavior_logp']), span_weight=[1.] * n,
                teacher_tokens=0, teacher_prompt_tokens=0, end_scored=True, spans=[(i, i + 1, i, i + 1) for i in range(n)],
                think_tokens=0)


READ_ONLY_TOOLS = {'read_file', 'run_command', 'list_files', 'search', 'grep', 'glob', 'find_files'}
CHANGES_FILES = re.compile(r'sed\s+-i|>|\btee\b|\bpatch\b|git\s+(apply|checkout|stash|reset|commit|add|restore|am|merge|rebase)'
                           r'|\b(mv|cp|rm|touch|mkdir|chmod|ln)\b|pip\s+install|setup\.py|python[0-9.]*\s+-c')


def tool_key(function):
    """One tool call as comparable text: name and canonical arguments."""
    arguments = function.get('arguments')
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            pass
    return function.get('name'), json.dumps(arguments, sort_keys=True)


def wasted_calls(calls):
    """Indices of calls that only repeat an earlier tool call while nothing could have changed in between.

    Repeated text is the easiest text for the teacher to predict, so the per-token signal favours it: in runs
    e4b-inkling-r1 and -r5 the student learned to rerun one `git grep` or `git status` until its budget ran out
    while the loss kept falling. A repeat after an edit (rerunning tests) is not wasted."""
    seen, wasted = set(), set()
    for call in calls:
        functions = [c['function'] for c in (call.get('message') or {}).get('tool_calls') or []]
        keys = [tool_key(f) for f in functions]
        if keys and all(k in seen for k in keys):
            wasted.add(call['index'])
        for function, key in zip(functions, keys):
            command = str(key[1])
            if function.get('name') not in READ_ONLY_TOOLS or (
                    function.get('name') == 'run_command' and CHANGES_FILES.search(command)):
                seen.clear()  # The workspace may have changed: earlier observations are stale.
            seen.add(key)
    return wasted


REPO_WRITES = re.compile(r"sed\s+-i|perl\s+-p?i|git\s+apply|\bpatch\s+-p|write_text\(|open\([^)]*,\s*['\"][wa]"
                         r"|(?:cat|tee)\s*>+\s*(?!/tmp/|/dev/)[\w./-]|>\s*(?!/tmp/|/dev/)[\w./-]+\.(?:py|pyi|cfg|toml|txt|rst|md)\b")
_UNCLEAN = re.compile(r'FAILED|Traceback|Error\b|\b[1-9]\d* failed')
SUBMIT_TURN = ('<|channel>thought\nThe fix is in place and my check passed, so I submit it now.\n<channel|>'
               '<|tool_call>call:submit_patch{}<tool_call|><|tool_response>')


def hindsight_submit(episode, student_tokenizer):
    """--hindsight: for a solved episode, (prompt_ids, target_ids) of submitting at the first state where the
    workspace already held the final patch and a command had just run clean (exit 0, no failure) after the last
    edit: the same patch, so the same solve, in fewer calls. None when there is no such state or the agent submitted
    there itself. r27: a third of solved attempts made their last edit by call 30-70 and then read until the
    200-call budget."""
    calls = read_calls(episode)
    def made(call):
        return [c['function'] for c in (call.get('message') or {}).get('tool_calls') or []]
    def observation(index):  # The tool results that follow call `index`, as the next request shows them.
        if index + 1 >= len(calls):
            return ''
        messages = calls[index + 1]['request']['messages']
        tail = []
        for message in reversed(messages):
            if message.get('role') != 'tool':
                break
            tail.append(str(message.get('content')))
        return '\n'.join(tail)
    def writes(function):
        if function.get('name') in ('edit_file', 'write_file'):
            return True
        command = str(tool_key(function)[1])
        return function.get('name') == 'run_command' and bool(REPO_WRITES.search(command)) \
            and 'cat > /tmp/w' not in command and 'tests/' not in command and 'test_' not in command
    last = max((i for i, call in enumerate(calls) if any(writes(f) for f in made(call))), default=None)
    if last is None:
        return None
    for j in range(last + 1, len(calls) - 1):
        functions = made(calls[j])
        if [f.get('name') for f in functions] == ['run_command']:
            result = observation(j)
            if '[exit 0]' in result and not _UNCLEAN.search(result):
                state = calls[j + 1]
                if state['problem'] or any(f.get('name') == 'submit_patch' for f in made(state)):
                    return None
                target = student_tokenizer(SUBMIT_TURN, add_special_tokens=False)['input_ids']
                return state['prompt_ids'], target, j + 1
    return None


def late_reads(calls, after):
    """Indices of calls past the `after`-th tool call that only read (read-only tools, commands that change no
    file); submitting or editing is never among them."""
    late, made = set(), 0
    for call in calls:
        functions = [c['function'] for c in (call.get('message') or {}).get('tool_calls') or []]
        if not functions:
            continue
        made += 1
        if made > after and all(f.get('name') in READ_ONLY_TOOLS and not (
                f.get('name') == 'run_command' and CHANGES_FILES.search(str(tool_key(f)[1]))) for f in functions):
            late.add(call['index'])
    return late


def build_episode(episode, student_tokenizer, teacher, repeat_penalty=0., mask_thinking=False, joint_opener=False,
                  unsorted_args=False, skip_first_call=False, free_tools=(), sample_calls=0, late_after=0,
                  late_penalty=0.):
    """Training sequences and exclusion accounting for one episode directory.

    With `repeat_penalty`, a turn that only repeats an earlier call (`wasted_calls`) gets no teacher credit: its
    advantage is -repeat_penalty per token instead (the teacher log-probability is set to the behaviour one minus
    the penalty, every span weighted). `mask_thinking` 2 masks only the text of the thinking: its first span (the
    choice to think) and its last (the close) stay scored. `skip_first_call`: the episode's first tool-call turn
    carries no loss (prompt c136 mandates it: a copied setup script). `free_tools`: the choice of one of these
    tools (the span holding `call:<name>`) carries no loss; its arguments stay scored. The teacher writes files
    through run_command scripts and gives the student's edit_file about -11 nats each time (r18/r19, 329 calls),
    while the student solves with edit_file (26% of such episodes against 1 of 25 with shell edits only).
    `sample_calls` K: only K of the episode's calls (a seeded random choice) are scored and trained, their span weights
    times calls/K so the episode keeps its weight (200-call episodes made an update take an hour).
    `late_penalty` P with `late_after` N: a read-only tool call (`late_reads`) after the episode's N-th tool call gets
    P less advantage per token, solved or not (r27: past twice the teacher's calls 80% of turns only read)."""
    calls = read_calls(episode)
    usable = [c for c in calls if c['problem'] not in ('no_response', 'missing_token_ids')]
    wasted = wasted_calls(calls) if repeat_penalty else set()
    late = late_reads(calls, late_after) - wasted if late_penalty and late_after else set()
    chosen, scale = None, 1.
    rest = [c for c in usable if c['index'] not in wasted]  # Wasted repeats are always trained, at weight 1.
    if sample_calls and len(rest) > sample_calls:
        chosen = {c['index'] for c in random.Random(str(episode)).sample(rest, sample_calls)} | wasted
        scale = len(rest) / sample_calls
    free = re.compile(r'call:(?:%s)(?![A-Za-z0-9_])' % '|'.join(map(re.escape, free_tools))) if free_tools else None
    first = next((c['index'] for c in calls if (c.get('message') or {}).get('tool_calls')), None)
    direct = {}  # Aligned tool-call turns by call index: did the turn start with the call (no thinking)?
    reasons, sequences, sizes = Counter(), [], Counter()
    stats = dict(calls=len(calls), aligned_calls=0, generated_tokens=0, supervised_tokens=0, masked_span_tokens=0,
                 tool_call_turns=0, repeated_calls=0, context_tokens=0, teacher_tokens=0, end_unscored=0,
                 wasted_calls=len(wasted), late_reads=len(late))
    previous = None
    for call in calls:
        made = [c['function'] for c in (call.get('message') or {}).get('tool_calls') or []]
        stats['generated_tokens'] += len(call.get('output_ids') or [])
        stats['tool_call_turns'] += bool(made)
        stats['repeated_calls'] += bool(made) and made == previous  # Same tool, same arguments, twice in a row.
        previous = made or previous
    for input_ids, members in chain(calls):
        turns = []
        for call, start in members:
            if chosen is not None and call['index'] not in chosen:
                continue
            try:
                scored = score_call(call, student_tokenizer, teacher, joint_opener, unsorted_args) if teacher is not None \
                    else unscored_call(call)
            except Unaligned as error:
                reasons[error.args[0]] += 1
                continue
            if call['index'] in wasted:
                behavior, sizes = Counter(), Counter(scored['token_span'])
                for logp, span in zip(call['behavior_logp'], scored['token_span']):
                    behavior[span] += logp
                scored['teacher_span_logp'] = [behavior[i] - repeat_penalty * sizes[i]
                                               for i in range(len(scored['teacher_span_logp']))]
                scored['span_weight'] = [1.] * len(scored['span_weight'])
            elif call['index'] in late:
                sizes = Counter(scored['token_span'])
                scored['teacher_span_logp'] = [t - late_penalty * sizes[i]
                                               for i, t in enumerate(scored['teacher_span_logp'])]
            if mask_thinking == 2:
                inside = [i for i, span in enumerate(scored['spans']) if span[1] <= scored['think_tokens']]
                for i in inside[1:-1]:
                    scored['span_weight'][i] = 0.
            elif mask_thinking:  # The teacher's view of the student's thinking is not trained on: only what follows it.
                scored['span_weight'] = [0. if s_hi <= scored['think_tokens'] else w
                                         for w, (_, s_hi, _, _) in zip(scored['span_weight'], scored['spans'])]
                if not scored['think_tokens']:  # Nor on the choice to skip it: the turn's first span (r15: the
                    scored['span_weight'][0] = 0.  # teacher gave that start probability 1, every time).
            if skip_first_call and call['index'] == first:
                scored['span_weight'] = [0.] * len(scored['span_weight'])
            if free is not None:
                held = {}  # A span's own tokens, in the student's order (arguments may have been compared sorted).
                for token, span in zip(call['output_ids'], scored['token_span']):
                    held.setdefault(span, []).append(token)
                for span, tokens in held.items():
                    if free.search(student_tokenizer.decode(tokens)):
                        scored['span_weight'][span] = 0.
            if scale != 1. and call['index'] not in wasted:
                scored['span_weight'] = [w * scale for w in scored['span_weight']]
            if call['message'].get('tool_calls'):
                direct[call['index']] = not scored['think_tokens']
            kept = sum(scored['span_weight'][s] for s in scored['token_span'])
            stats['aligned_calls'] += 1
            stats['supervised_tokens'] += int(kept)
            stats['masked_span_tokens'] += len(scored['token_span']) - int(kept)
            stats['teacher_tokens'] += scored['teacher_tokens']
            stats['end_unscored'] += not scored['end_scored']
            for s_lo, s_hi, _, _ in scored['spans']:
                sizes[min(s_hi - s_lo, 9)] += 1
            turns.append(dict(call=call['index'], start=start, stop=start + len(call['output_ids']),
                              behavior_logp=call['behavior_logp'], token_span=scored['token_span'],
                              teacher_span_logp=scored['teacher_span_logp'], span_weight=scored['span_weight']))
        if turns:
            stats['context_tokens'] += len(input_ids)
            sequences.append(dict(input_ids=input_ids, turns=turns))
    order = [direct[index] for index in sorted(direct)]  # P(direct | previous direct) = direct_after_direct / after_direct.
    stats.update(direct_call_turns=sum(order), after_direct=sum(order[:-1]), after_think=len(order[1:]) - sum(order[:-1]),
                 direct_after_direct=sum(a and b for a, b in zip(order, order[1:])),
                 direct_after_think=sum(b and not a for a, b in zip(order, order[1:])))
    stats.update(excluded=dict(reasons), sequences=len(sequences),
                 span_student_tokens={str(k) + ('+' if k == 9 else ''): v for k, v in sorted(sizes.items())})
    return dict(sequences=sequences, stats=stats)


def episode_reward(row):
    """Outcome of one training episode: 1 solved, else 0. Unsolved outcomes are not ranked: in run e4b-inkling-r4 a
    -1 for running out of tool calls (0 for any other failure) taught the student to submit an empty patch early
    (empty submissions 1/32 at update 10, 31/32 at update 29, solves 16/32 to 0)."""
    return 1. if row.get('resolved') else 0.


def reweight(sequences, scale, bonus):
    """(Turns marked `hindsight` keep their own weights and advantage.)"""
    _reweight([dict(s, turns=[t for t in s['turns'] if not t.get('hindsight')]) for s in sequences], scale, bonus)


def _reweight(sequences, scale, bonus):
    """In place: every span weight times `scale` (equal weight per episode in the group's token mean) and `bonus`
    added to each span's advantage per student token (a reward beside the teacher's score: A = log q - log p + bonus
    for every token; it enters through the teacher log-probability, which the loss uses only in A)."""
    for sequence in sequences:
        for turn in sequence['turns']:
            sizes = Counter(turn['token_span'])
            turn['span_weight'] = [w * scale for w in turn['span_weight']]
            turn['teacher_span_logp'] = [t + bonus * sizes[i] for i, t in enumerate(turn['teacher_span_logp'])]
