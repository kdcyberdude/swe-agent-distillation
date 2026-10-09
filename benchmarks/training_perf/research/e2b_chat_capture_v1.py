"""Prospective synchronous E2B chat capture; no server or episode starts here.

The parent supplies frozen actor identity, an engine-terminal directory and the
qualified cycle core. This diagnostic serializes acting requests (512 tokens),
retains original HTTP bytes, and keeps frozen compactor calls out of training.
"""
import hashlib
import json
import math
from pathlib import Path
import uuid
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from e2b_public_episode_v1 import MODEL, require, sha
from e2b_actor_chat_entry_v1 import SERVING_SHA


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def parse_chat(body, response, terminal):
    require(response['model'] == body['model'] and response['id'] == 'chatcmpl-' + body['request_id']
            and len(response['choices']) == 1, 'Exact local response identity required')
    choice, usage = response['choices'][0], response['usage']
    prompt, tokens = response['prompt_token_ids'], choice['token_ids']
    content = choice['logprobs']['content']
    require(isinstance(prompt, list) and prompt and isinstance(tokens, list) and tokens
            and all(type(token) is int and token >= 0 for token in prompt + tokens)
            and len(prompt) + len(tokens) <= 32768 and len(tokens) <= body['max_tokens']
            and len(content) == len(tokens), 'Original represented prompt/actions required')
    scores = [item['logprob'] for item in content]
    require(all(item['token'] == f'token_id:{token}' and type(score) in (int, float)
                and math.isfinite(score) and score <= 0 for item, token, score in zip(content, tokens, scores)),
            'Original selected score/action alignment differs')
    require(usage['prompt_tokens'] == len(prompt) and usage['completion_tokens'] == len(tokens)
            and usage['total_tokens'] == len(prompt) + len(tokens), 'HTTP token counts differ')
    require(terminal['kind'] == 'e2b_actual_engine_terminal_v1' and terminal['finished'] is True
            and terminal['model'] == body['model'] and terminal['request_id'] == response['id']
            and terminal['engine_request_id'] == response['id'] and terminal['choice_index'] == 0
            and terminal['prompt_token_ids'] == prompt and terminal['token_ids'] == tokens
            and terminal['finish_reason'] in ('stop', 'length')
            and terminal['stop_reason'] == choice.get('stop_reason'), 'Actual engine terminal/token correspondence differs')
    # Tool parsing may replace the HTTP finish reason. The engine evidence above
    # supplies the original reason, including a length-capped tool response.
    require(choice['finish_reason'] == terminal['finish_reason'] or
            (choice['finish_reason'] == 'tool_calls' and bool(choice['message'].get('tool_calls'))),
            'Unclean/transformed HTTP terminal lacks actual tool evidence')
    return prompt, tokens, scores


class Capture:
    def __init__(self, *, run_dir, endpoint, identity, seed, adapter_directory,
                 terminal_directory, API_server_pid, observer_sha256, core):
        self.run_dir, self.endpoint, self.identity, self.seed = Path(run_dir), endpoint, identity, seed
        self.adapter_directory, self.terminal_directory = adapter_directory, Path(terminal_directory)
        self.API_server_pid, self.observer_sha256 = API_server_pid, observer_sha256
        self.core, self.rows, self.active, self.original_send = core, [], False, None
        parsed = urlsplit(endpoint)
        require(parsed.scheme == 'http' and parsed.hostname == '127.0.0.1'
                and parsed.port in range(18080, 18086) and parsed.path == '/v1', 'Reserved loopback actor only')

    def post(self, path, body, timeout=30):
        data = json.dumps(body, separators=(',', ':')).encode()
        request = Request(self.endpoint.removesuffix('/v1') + path, data=data,
                          headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode()
        return json.loads(raw), raw

    def rpc(self, method, args, path):
        result, raw = self.post('/collective_rpc', {'method': method, 'args': args, 'kwargs': {}, 'timeout': 30}, 35)
        write(path, {'method': method, 'args': args, 'response_utf8': raw,
                     'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
        require(len(result['results']) == 1 and isinstance(result['results'][0], dict), 'Actual TP1 worker witness required')
        return result['results'][0]

    def send(self, client, request, *args, **kwargs):
        import httpx
        if request.url.path != '/v1/chat/completions':
            return self.original_send(client, request, *args, **kwargs)
        require(str(request.url) == self.endpoint + '/chat/completions' and request.method == 'POST',
                'Only bound local acting/compactor chat transport admitted')
        original_raw = request.read().decode()
        body = json.loads(original_raw)
        if body['model'] == MODEL:
            require(body.get('chat_template_kwargs') == {'enable_thinking': False}, 'Frozen base may only compact')
            return self.original_send(client, request, *args, **kwargs)
        require(body['model'] == self.identity['actor_alias'] and not body.get('stream', False)
                and body.get('n', 1) == 1 and body['temperature'] == 1 and body['top_p'] == 1
                and body['seed'] == self.seed and body.get('top_k') == 0
                and type(body.get('max_tokens')) is int and 0 < body['max_tokens'] <= 512
                and not self.active and len(self.rows) < 2, 'Bounded neutral one-request actor capture required')
        body.update(request_id='e2b-' + uuid.uuid4().hex, return_token_ids=True, return_tokens_as_token_ids=True,
                    logprobs=True, top_logprobs=0)
        # Installed chat serving uses the single-prompt ID unchanged. Completion
        # serving's -0 suffix is a different protocol and cannot be reused here.
        external = 'chatcmpl-' + body['request_id']
        prefix = self.run_dir / f'chat{len(self.rows)}'
        token_body = {key: body[key] for key in ('model', 'messages', 'tools', 'chat_template_kwargs') if key in body}
        tokenized, raw = self.post('/tokenize', token_body)
        write(prefix.with_suffix('.tokenize.json'), {'request': token_body, 'response_utf8': raw})
        prompt = tokenized['tokens']
        require(tokenized['count'] == len(prompt) and prompt and len(prompt) + body['max_tokens'] <= 32768,
                'Actual tokenized prompt must leave admitted output room')
        arm_path, sampler_path = prefix.with_suffix('.arm.json'), prefix.with_suffix('.sampler.json')
        armed = self.rpc('e2b_begin_distribution_witness', [external,
            hashlib.sha256(json.dumps(prompt, separators=(',', ':')).encode()).hexdigest(),
            self.identity['actor_alias'], str(self.adapter_directory), body['max_tokens']], arm_path)
        require(armed['armed'] and armed['worker_pid'] == self.identity['actor_worker_pid'], 'Current actual actor epoch required')
        self.active = True
        try:
            headers = {key: value for key, value in request.headers.items() if key.lower() != 'content-length'}
            extensions = {**request.extensions, 'timeout': {'connect': 5., 'read': 60., 'write': 5., 'pool': 5.}}
            sent = json.dumps(body, separators=(',', ':')).encode()
            bound = httpx.Request(request.method, request.url, headers=headers, content=sent, extensions=extensions)
            response = self.original_send(client, bound, *args, **kwargs)
            raw = response.read().decode()
            write(prefix.with_suffix('.http.json'), {'original_request_utf8': original_raw, 'request_utf8': sent.decode(),
                'response_utf8': raw, 'response_sha256': hashlib.sha256(raw.encode()).hexdigest(),
                'HTTP_status': response.status_code})
            witness = self.rpc('e2b_take_distribution_witness', [external], sampler_path)
            self.active = False
            require(response.status_code == 200, 'Actual acting HTTP failed')
            parsed = json.loads(raw)
            terminal_path = self.terminal_directory / (parsed['id'] + '.json')
            terminal = json.loads(terminal_path.read_text())
            require(terminal['API_server_pid'] == self.API_server_pid
                    and terminal['observer_source_sha256'] == self.observer_sha256
                    and terminal['serving_source_sha256'] == SERVING_SHA,
                    'Actual original API process/observer source differs')
            actual_prompt, tokens, scores = parse_chat(body, parsed, terminal)
            require(actual_prompt == prompt, 'Live tokenizer/actual acting prompt IDs differ')
            self.core.validate_observed_density(witness=witness, prompt_ids=prompt, returned_ids=tokens,
                old_logprobs=scores, finish_reason=terminal['finish_reason'], stop_reason=terminal['stop_reason'],
                seed=self.seed, identity=self.identity, request_id=external)
            self.rows.append({**witness, 'finish_reason': terminal['finish_reason'], 'stop_reason': terminal['stop_reason'],
                'request_seed': self.seed, 'transport_finish_reason': parsed['choices'][0]['finish_reason'],
                'sampler_source': {'path': str(sampler_path.resolve()), 'sha256': sha(sampler_path)},
                'engine_terminal_source': {'path': str(terminal_path.resolve()), 'sha256': sha(terminal_path)},
                'direct_source_sha256': {str(path.resolve()): sha(path) for path in (
                    sampler_path, terminal_path, arm_path, prefix.with_suffix('.http.json'), prefix.with_suffix('.tokenize.json'))}})
            return response
        finally:
            if self.active:
                # Preserve the triggering failure if an already failed actor
                # cannot disarm; parent still owns and terminates that actor.
                try:
                    self.rpc('e2b_take_distribution_witness', [external], prefix.with_suffix('.failed-disarm.json'))
                except Exception as cleanup_error:
                    write(prefix.with_suffix('.disarm-error.json'), {'error': str(cleanup_error)})
                finally:
                    self.active = False

    def __enter__(self):
        import httpx
        self.original_send = httpx.Client.send
        capture = self
        def send(client, request, *args, **kwargs):
            return capture.send(client, request, *args, **kwargs)
        httpx.Client.send = send
        return self

    def __exit__(self, exc_type, exc, traceback):
        import httpx
        httpx.Client.send = self.original_send
        write(self.run_dir / 'density-calls.json', self.rows)
        if exc is not None:
            write(self.run_dir / 'capture-failure.json', {'status': 'failed', 'error': str(exc), 'completed_calls': len(self.rows)})
