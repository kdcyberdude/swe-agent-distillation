"""Frozen-teacher scoring of forced text through SGLang's native /generate endpoint.

The teacher prompt is the student's recorded request (same messages and tools)
rendered with the teacher's own chat template; the forced tokens are the
teacher-template rendering of the student's turn. Input log-probabilities cover
every forced token, however unlikely, so no top-k list is involved.
"""
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def normalized(messages):
    """Tool-call arguments as objects, which the teacher template requires."""
    result = []
    for message in messages:
        if message.get('tool_calls'):
            message = dict(message, tool_calls=[
                dict(call, function=dict(call['function'], arguments=json.loads(call['function']['arguments'])
                     if isinstance(call['function']['arguments'], str) else call['function']['arguments']))
                for call in message['tool_calls']])
        result.append(message)
    return result


class Teacher:
    def __init__(self, url, tokenizer, reasoning_effort=0.0, context_length=32768, timeout=600):
        self.url, self.tokenizer = url.rstrip('/'), tokenizer
        self.template = dict(reasoning_effort=reasoning_effort)
        self.context_length, self.timeout = context_length, timeout

    def render(self, messages, tools):
        return self.tokenizer.apply_chat_template(normalized(messages), tools=tools or None, tokenize=False,
                                                  **self.template)

    def score(self, prefix_ids, forced_ids):
        """Teacher log-probability of each forced token given everything before it."""
        # SGLang reports no log-probability for the token at logprob_start_len itself (its row holds None),
        # so start one token early, on the last prefix token.
        body = dict(input_ids=prefix_ids + forced_ids, return_logprob=True, logprob_start_len=len(prefix_ids) - 1,
                    sampling_params=dict(max_new_tokens=1, temperature=0))
        request = Request(self.url + '/generate', data=json.dumps(body).encode(),
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=self.timeout) as response:
            rows = json.load(response)['meta_info']['input_token_logprobs'][1:]
        if [row[1] for row in rows] != forced_ids or any(row[0] is None for row in rows):
            raise RuntimeError('Teacher returned log-probabilities for other tokens than the forced ones')
        return [row[0] for row in rows]

    def complete(self, request, max_tokens=2048, note=None):
        """The teacher's own next turn for a recorded chat request (`run.py --corrections`): the first choice of a
        chat completion on the same messages and tools, sampled as the --teacher-generate harness samples
        (temperature 1, top-p 1, the run's reasoning effort). The server needs its tool-call and reasoning parsers.
        `note` is added to the end of the system prompt of the teacher's copy of the request only."""
        messages = request['messages']
        if note and messages and messages[0].get('role') == 'system':
            first = dict(messages[0])
            first['content'] = first['content'] + note if isinstance(first['content'], str) else \
                first['content'][:-1] + [dict(first['content'][-1], text=first['content'][-1]['text'] + note)]
            messages = [first] + messages[1:]
        body = dict(model='Inkling-2-Mini', messages=messages, max_tokens=max_tokens, temperature=1.0,
                    top_p=1.0, chat_template_kwargs=self.template)
        if request.get('tools'):
            body['tools'] = request['tools']
        for attempt in range(3):
            try:
                with urlopen(Request(self.url + '/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'}), timeout=self.timeout) as response:
                    return json.load(response)['choices'][0]
            except HTTPError as error:
                if error.code < 500 or attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))
