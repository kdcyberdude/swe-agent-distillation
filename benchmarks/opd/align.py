"""Align one Gemma 4 student turn with its Inkling 2 teacher rendering.

The two models write the same action in different surface forms (tool-call
syntax, JSON escaping, control tokens) and different tokenizations. The turn is
therefore cut into ordered units that mean the same thing on both sides:

* text units: reasoning, reply text, tool name, argument keys, string argument
  values. Character k of the unit is the same character on both sides (the
  teacher side may JSON-escape it).
* atoms: everything structural between text units (`<|tool_call>call:` on the
  student side, `<|message_model|>` on the teacher side, ...). An atom has no
  inner boundary.

A span is the smallest run of units whose two ends are token boundaries in both
tokenizations. Every generated student token belongs to exactly one span.
"""
from bisect import bisect_left
import json

Q = '<|"|>'
CALL_OPEN, CALL_CLOSE = '<|tool_call>', '<tool_call|>'
CHANNEL_OPEN, CHANNEL_CLOSE = '<|channel>', '<channel|>'
STOPS = ('<|tool_response>', '<turn|>', '<eos>')
T_MODEL, T_END, T_STOP = '<|message_model|>', '<|end_message|>', '<|content_model_end_sampling|>'


class Unaligned(Exception):
    """The turn cannot be compared; args[0] is the exclusion reason."""


def student_starts(tokenizer, ids, left_context):
    """Decoded turn text and the character start of every generated token.

    Decoding is incremental so a token's text is what it adds after the real
    preceding tokens; tokens that end inside a UTF-8 character add nothing and
    share their start with the token that completes it.
    """
    everything = list(left_context) + list(ids)
    def decode(a, b):
        return tokenizer.decode(everything[a:b], skip_special_tokens=False)
    prefix, read, text, starts = 0, len(left_context), '', []
    for i in range(len(left_context), len(everything)):
        starts.append(len(text))
        old, new = decode(prefix, read), decode(prefix, i + 1)
        if len(new) > len(old) and not new.endswith('�'):
            text += new[len(old):]
            prefix, read = read, i + 1
    if read < len(everything):
        text += decode(prefix, len(everything))[len(decode(prefix, read)):]
    if text != decode(0, len(everything))[len(decode(0, len(left_context))):]:
        raise Unaligned('student_detokenize')
    return text, starts


def teacher_starts(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    starts = [a for a, _ in encoded['offset_mapping']]
    if starts != sorted(starts) or (starts and starts[0] != 0):
        raise Unaligned('teacher_offsets')
    return encoded['input_ids'], starts


def _space(text, i, stop):
    while i < stop and text[i] in ' \n\t':
        i += 1
    return i


def _close(text, i, stop):
    """Index after the bracket that closes the one at i, skipping strings."""
    depth = 0
    while i < stop:
        if text.startswith(Q, i):
            end = text.find(Q, i + len(Q), stop)
            if end < 0:
                break
            i = end + len(Q)
            continue
        depth += text[i] in '{['
        depth -= text[i] in '}]'
        i += 1
        if depth == 0:
            return i
    raise Unaligned('tool_args_syntax')


def parse_student(text, in_thought=False):
    """Positions of the parts of a raw Gemma 4 turn.

    Returns dict(end, think, content, calls); positions index `text`.
    """
    end = next((stop for stop in STOPS if text.endswith(stop)), None)
    body = len(text) - len(end or '')
    i, think = 0, None
    if not in_thought and not text.startswith(CHANNEL_OPEN):
        # With thinking off E4B still often writes prose and ends it with the channel-close token; the
        # server then reports that prose as reasoning. Read it the same way.
        close = text.find(CHANNEL_CLOSE, 0, body)
        in_thought = close >= 0 and CHANNEL_OPEN not in text[:close] and CALL_OPEN not in text[:close]
    if in_thought or text.startswith(CHANNEL_OPEN):
        start = 0 if in_thought else len(CHANNEL_OPEN)
        if not in_thought and text.startswith('thought\n', start):
            start += len('thought\n')
        close = text.find(CHANNEL_CLOSE, start, body)
        if close < 0:
            raise Unaligned('unterminated_thinking')
        think, i = (start, close), close + len(CHANNEL_CLOSE)
    if text.find(CHANNEL_OPEN, i, body) >= 0:
        raise Unaligned('late_thinking')
    first = text.find(CALL_OPEN, i, body)
    content = (i, body if first < 0 else first)
    calls, i = [], content[1]
    while i < body:
        if text[i] in ' \n\t':
            i += 1
            continue
        if not text.startswith(CALL_OPEN + 'call:', i):
            raise Unaligned('text_after_tool_call')
        name = i + len(CALL_OPEN) + 5
        brace = name
        while brace < body and (text[brace].isalnum() or text[brace] == '_'):
            brace += 1
        close = text.find(CALL_CLOSE, brace, body)
        if brace == name or text[brace:brace + 1] != '{' or close < 0:
            raise Unaligned('tool_call_syntax')
        last = close
        while last > brace and text[last - 1] in ' \n\t':
            last -= 1
        if last - 1 <= brace or text[last - 1] != '}':
            raise Unaligned('tool_call_syntax')
        args, k, stop = [], brace + 1, last - 1
        while True:
            k = _space(text, k, stop)
            if k >= stop:
                break
            if args:
                if text[k] != ',':
                    raise Unaligned('tool_args_syntax')
                k = _space(text, k + 1, stop)
            colon = text.find(':', k, stop)
            key = text[k:colon] if colon >= 0 else ''
            if not key or not all(c.isalnum() or c == '_' for c in key):
                raise Unaligned('tool_args_syntax')
            v = _space(text, colon + 1, stop)
            if text.startswith(Q, v):
                v += len(Q)
                e = text.find(Q, v, stop)
                if e < 0:
                    raise Unaligned('tool_args_syntax')
                args.append(dict(key=(k, colon), value=(v, e), string=True))
                k = e + len(Q)
            else:
                if text[v:v + 1] in ('{', '['):
                    e = _close(text, v, stop)
                else:
                    e = text.find(',', v, stop)
                    e = stop if e < 0 else e
                    while e > v and text[e - 1] in ' \n\t':
                        e -= 1
                if e == v:
                    raise Unaligned('tool_args_syntax')
                args.append(dict(key=(k, colon), value=(v, e), string=False))
                k = e
        calls.append(dict(name=(name, brace), args=args, end=close + len(CALL_CLOSE)))
        i = close + len(CALL_CLOSE)
    return dict(end=end, think=think, content=content, calls=calls)


def canonical_message(message):
    """Reasoning, reply text and tool calls of a recorded chat response message."""
    calls = []
    for call in message.get('tool_calls') or []:
        arguments = call['function'].get('arguments') or {}
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        calls.append((call['function']['name'], arguments))
    return dict(reasoning=(message.get('reasoning_content') or message.get('reasoning') or '').strip(),
                content=(message.get('content') or '').strip(), calls=calls)


def teacher_message(canonical):
    """The assistant message the teacher template renders for a canonical turn."""
    message = dict(role='assistant', content=canonical['content'])
    if canonical['reasoning']:
        message['reasoning_content'] = canonical['reasoning']
    if canonical['calls']:
        message['tool_calls'] = [dict(type='function', function=dict(name=name, arguments=arguments))
                                 for name, arguments in canonical['calls']]
    return message


def build_units(text, parsed, canonical):
    """Ordered units [(student_stop, teacher_text, teacher_marks)].

    Each unit covers student text up to student_stop. teacher_marks is None for
    an atom; for a text unit it lists the teacher offset after each character.
    """
    units, cursor = [], [0]

    def atom(stop, teacher):
        if stop < cursor[0]:
            raise Unaligned('parse_order')
        if stop > cursor[0] or teacher:
            units.append((stop, teacher, None))
        cursor[0] = stop

    def same(stop, value, escape=False):
        if text[cursor[0]:stop] != value:
            raise Unaligned('parse_mismatch')
        pieces = [json.dumps(c, ensure_ascii=False)[1:-1] for c in value] if escape else list(value)
        if escape and ''.join(pieces) != json.dumps(value, ensure_ascii=False)[1:-1]:
            raise Unaligned('json_escape')
        marks, total = [], 0
        for piece in pieces:
            total += len(piece)
            marks.append(total)
        if value:
            units.append((stop, ''.join(pieces), marks))
        cursor[0] = stop

    def trimmed(region, opening, closing, stop, value):
        raw = text[region[0]:region[1]]
        if raw.strip() != value:
            raise Unaligned('parse_mismatch')
        lead = region[0] + len(raw) - len(raw.lstrip())
        atom(lead, opening)
        same(lead + len(value), value)
        atom(stop, closing)

    reasoning, content, calls = canonical['reasoning'], canonical['content'], canonical['calls']
    if parsed['think']:
        close = parsed['think'][1] + len(CHANNEL_CLOSE)
        if reasoning:
            trimmed(parsed['think'], T_MODEL + '<|content_thinking|>', T_END, close, reasoning)
        elif text[parsed['think'][0]:parsed['think'][1]].strip():
            raise Unaligned('parse_mismatch')
        else:
            atom(close, '')
    elif reasoning:
        raise Unaligned('parse_mismatch')
    if content or not (calls or reasoning):
        trimmed(parsed['content'], T_MODEL + '<|content_text|>', T_END, parsed['content'][1], content)
    elif text[parsed['content'][0]:parsed['content'][1]].strip():
        raise Unaligned('parse_mismatch')
    else:
        atom(parsed['content'][1], '')
    if len(parsed['calls']) != len(calls):
        raise Unaligned('parse_mismatch')
    for call, (name, arguments) in zip(parsed['calls'], calls):
        keys = [text[a['key'][0]:a['key'][1]] for a in call['args']]
        if keys != list(arguments):
            raise Unaligned('parse_mismatch')
        if keys != sorted(keys):  # The teacher template sorts keys; another order is another string.
            raise Unaligned('unsorted_tool_args')
        atom(call['name'][0], T_MODEL)
        same(call['name'][1], name)
        pending = '<|content_invoke_tool_json|>{"name":' + json.dumps(name) + ',"args":{'
        for index, (arg, key) in enumerate(zip(call['args'], keys)):
            value = arguments[key]
            atom(arg['key'][0], pending + (',' if index else '') + '"')
            same(arg['key'][1], key)
            if arg['string']:
                if not isinstance(value, str):
                    raise Unaligned('parse_mismatch')
                atom(arg['value'][0], '":"')
                same(arg['value'][1], value, escape=True)
                pending = '"'
            else:
                atom(arg['value'][0], '":')
                atom(arg['value'][1], json.dumps(value, ensure_ascii=False, separators=(',', ':')))
                pending = ''
        atom(call['end'], pending + '}}' + T_END)
    if parsed['end']:
        atom(len(text), T_STOP)
    elif cursor[0] != len(text):
        raise Unaligned('parse_order')
    return units


def spans_from_units(units, s_starts, s_length, t_starts, t_length):
    """Token ranges [(s_lo, s_hi, t_lo, t_hi)] between shared token boundaries."""
    s_set, t_set = set(s_starts) | {s_length}, set(t_starts) | {t_length}
    shared, s, t = [(0, 0)], 0, 0
    for s_stop, t_text, marks in units:
        if marks is None:
            candidates = [(s_stop, t + len(t_text))]
        else:
            candidates = [(s + k + 1, t + mark) for k, mark in enumerate(marks)]
        for point in candidates:
            if point[0] in s_set and point[1] in t_set and point != shared[-1]:
                shared.append(point)
        s, t = s_stop, t + len(t_text)
    if (s, t) != (s_length, t_length) or shared[-1] != (s, t):
        raise Unaligned('unit_coverage')
    spans = []
    for (s_a, t_a), (s_b, t_b) in zip(shared, shared[1:]):
        spans.append([bisect_left(s_starts, s_a), bisect_left(s_starts, s_b),
                      bisect_left(t_starts, t_a), bisect_left(t_starts, t_b)])
    spans[-1][1], spans[-1][3] = len(s_starts), len(t_starts)  # Zero-width tokens at the very end.
    merged = []
    for span in spans:  # A span needs tokens on both sides; an empty one joins its successor.
        if merged and (merged[-1][0] == merged[-1][1] or merged[-1][2] == merged[-1][3]):
            merged[-1][1], merged[-1][3] = span[1], span[3]
        else:
            merged.append(span)
    if len(merged) > 1 and (merged[-1][0] == merged[-1][1] or merged[-1][2] == merged[-1][3]):
        last = merged.pop()
        merged[-1][1], merged[-1][3] = last[1], last[3]
    if not merged or merged[0][0] == merged[0][1] or merged[0][2] == merged[0][3]:
        raise Unaligned('empty_side')
    return [tuple(span) for span in merged]


def align_turn(student_tokenizer, teacher_tokenizer, output_ids, left_context, message,
               in_thought=False, natural_stop=True, rendered_teacher=None):
    """Align one generated turn. Raises Unaligned(reason) when it cannot be compared.

    message: the recorded response message (what the harness parsed and fed back).
    natural_stop: the server reported a normal stop rather than a length cut.
    rendered_teacher: the teacher chat template's own rendering of this turn; the
    unit construction must reproduce it exactly.
    Returns dict(teacher_ids, teacher_text, spans, end_scored).
    """
    if not natural_stop:
        raise Unaligned('truncated_turn')
    text, s_starts = student_starts(student_tokenizer, output_ids, left_context)
    parsed = parse_student(text, in_thought)
    canonical = canonical_message(message)
    units = build_units(text, parsed, canonical)
    teacher_text = ''.join(unit[1] for unit in units)
    expected = rendered_teacher
    if expected is not None and not parsed['end']:
        # The server did not return the stop token, so the teacher's stop is left unscored.
        if not expected.endswith(T_STOP):
            raise Unaligned('teacher_render_mismatch')
        expected = expected[:-len(T_STOP)]
    if expected is not None and teacher_text != expected:
        raise Unaligned('teacher_render_mismatch')
    teacher_ids, t_starts = teacher_starts(teacher_tokenizer, teacher_text)
    spans = spans_from_units(units, s_starts, len(text), t_starts, len(teacher_text))
    think_stop = parsed['think'][1] + len(CHANNEL_CLOSE) if parsed['think'] else 0
    return dict(teacher_ids=teacher_ids, teacher_text=teacher_text, spans=spans, end_scored=bool(parsed['end']),
                student_text=text, think_tokens=bisect_left(s_starts, think_stop))  # Student tokens of the thinking.
